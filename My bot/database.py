import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, List
import pymongo
from pymongo import MongoClient, ASCENDING, DESCENDING
import uuid
import string
import random

logger = logging.getLogger(__name__)
UTC = timezone.utc

def get_current_time():
    return datetime.now(UTC)

def make_aware(dt):
    if dt is None:
        return None
    if hasattr(dt, 'tzinfo') and dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt

def generate_key(length: int = 16) -> str:
    characters = string.ascii_uppercase + string.digits
    return ''.join(random.choices(characters, k=length))

class Database:
    def __init__(self, mongodb_uri: str, database_name: str, trial_duration_hours: int):
        self.client = MongoClient(mongodb_uri)
        self.db = self.client[database_name]
        self.users = self.db.users
        self.attacks = self.db.attacks
        self.resellers = self.db.resellers
        self.allowed_groups = self.db.allowed_groups
        self.keys = self.db.keys
        self.broadcast_history = self.db.broadcast_history
        self.hosted_bots = self.db.hosted_bots
        self.settings = self.db.settings
        self.reseller_transactions = self.db.reseller_transactions
        self.owners = self.db.owners
        self.referral_codes = self.db.referral_codes
        self.blocked_users = self.db.blocked_users
        self.apk_files = self.db.apk_files  # Add APK files collection
        self.apk_downloads = self.db.apk_downloads  # Add APK downloads collection
        self.trial_duration_hours = trial_duration_hours
        
        self._setup_indexes()
    
    def _setup_indexes(self):
        try:
            self.users.delete_many({"user_id": None})
            self.users.delete_many({"user_id": {"$exists": False}})
        except Exception as e:
            logger.error(f"Error cleaning users collection: {e}")
        
        try:
            self.users.drop_indexes()
            self.attacks.drop_indexes()
        except Exception as e:
            logger.info(f"No existing indexes to drop: {e}")
        
        try:
            self.attacks.create_index([("timestamp", DESCENDING)])
            self.attacks.create_index([("user_id", ASCENDING)])
            self.attacks.create_index([("status", ASCENDING)])
            self.users.create_index([("user_id", ASCENDING)], unique=True, sparse=True)
            self.resellers.create_index([("user_id", ASCENDING)], unique=True)
            self.resellers.create_index([("created_by", ASCENDING)])
            self.allowed_groups.create_index([("group_id", ASCENDING)], unique=True)
            self.keys.create_index([("key", ASCENDING)], unique=True)
            self.keys.create_index([("created_by", ASCENDING)])
            self.keys.create_index([("redeemed_by", ASCENDING)])
            self.keys.create_index([("is_redeemed", ASCENDING)])
            self.keys.create_index([("expires_at", ASCENDING)])
            self.keys.create_index([("is_trial", ASCENDING)])
            self.broadcast_history.create_index([("timestamp", DESCENDING)])
            self.broadcast_history.create_index([("sent_by", ASCENDING)])
            self.hosted_bots.create_index([("bot_token", ASCENDING)], unique=True)
            self.hosted_bots.create_index([("owner_id", ASCENDING)])
            self.hosted_bots.create_index([("status", ASCENDING)])
            self.settings.create_index([("key", ASCENDING)], unique=True)
            self.reseller_transactions.create_index([("reseller_id", ASCENDING)])
            self.reseller_transactions.create_index([("timestamp", DESCENDING)])
            self.owners.create_index([("user_id", ASCENDING)], unique=True)
            self.referral_codes.create_index([("code", ASCENDING)], unique=True)
            self.referral_codes.create_index([("expires_at", ASCENDING)])
            self.blocked_users.create_index([("user_id", ASCENDING)], unique=True)
            self.blocked_users.create_index([("blocked_at", DESCENDING)])
            self.apk_files.create_index([("file_name", ASCENDING)], unique=True)
            self.apk_files.create_index([("uploaded_at", DESCENDING)])
            self.apk_files.create_index([("is_active", ASCENDING)])
            self.apk_downloads.create_index([("user_id", ASCENDING)])
            self.apk_downloads.create_index([("downloaded_at", DESCENDING)])
            logger.info("Created all database indexes")
        except Exception as e:
            logger.error(f"Error creating indexes: {e}")
    
    # Blocked Users Methods
    def is_user_blocked(self, user_id: int) -> bool:
        """Check if a user is blocked"""
        try:
            blocked = self.blocked_users.find_one({"user_id": user_id})
            return blocked is not None
        except Exception as e:
            logger.error(f"Error checking blocked user: {e}")
            return False
    
    def block_user(self, user_id: int, reason: str, blocked_by: int, blocked_by_name: str) -> bool:
        """Block a user from using the bot"""
        try:
            # Check if already blocked
            if self.is_user_blocked(user_id):
                return False
            
            # Get user info
            user = self.get_user(user_id)
            username = user.get('username', 'Unknown') if user else 'Unknown'
            
            blocked_data = {
                "user_id": user_id,
                "username": username,
                "reason": reason,
                "blocked_by": blocked_by,
                "blocked_by_name": blocked_by_name,
                "blocked_at": get_current_time(),
                "is_blocked": True
            }
            self.blocked_users.insert_one(blocked_data)
            logger.info(f"Blocked user {user_id}: {reason}")
            return True
        except Exception as e:
            logger.error(f"Error blocking user: {e}")
            return False
    
    def unblock_user(self, user_id: int) -> bool:
        """Unblock a user"""
        try:
            result = self.blocked_users.delete_one({"user_id": user_id})
            if result.deleted_count > 0:
                logger.info(f"Unblocked user {user_id}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error unblocking user: {e}")
            return False
    
    def get_blocked_users(self, limit: int = 100) -> List[Dict]:
        """Get list of blocked users"""
        try:
            blocked = list(self.blocked_users.find().sort("blocked_at", -1).limit(limit))
            for b in blocked:
                if b.get("blocked_at"):
                    b["blocked_at"] = make_aware(b["blocked_at"])
            return blocked
        except Exception as e:
            logger.error(f"Error getting blocked users: {e}")
            return []
    
    def get_blocked_user_info(self, user_id: int) -> Optional[Dict]:
        """Get blocked user info"""
        try:
            blocked = self.blocked_users.find_one({"user_id": user_id})
            if blocked and blocked.get("blocked_at"):
                blocked["blocked_at"] = make_aware(blocked["blocked_at"])
            return blocked
        except Exception as e:
            logger.error(f"Error getting blocked user info: {e}")
            return None
    
    # Global Personal Access Methods
    def set_global_personal_access(self, enabled: bool) -> bool:
        try:
            self.settings.update_one(
                {"key": "global_personal_access"},
                {"$set": {"value": enabled, "updated_at": get_current_time()}},
                upsert=True
            )
            logger.info(f"Global personal access set to: {enabled}")
            return True
        except Exception as e:
            logger.error(f"Error setting global personal access: {e}")
            return False

    def get_global_personal_access(self) -> bool:
        try:
            setting = self.settings.find_one({"key": "global_personal_access"})
            return setting.get("value", False) if setting else False
        except Exception as e:
            logger.error(f"Error getting global personal access: {e}")
            return False

    def update_all_users_personal_access(self, enabled: bool) -> Dict:
        try:
            result = self.users.update_many(
                {},
                {"$set": {"can_use_personal": enabled}}
            )
            logger.info(f"Updated {result.modified_count} users with personal access: {enabled}")
            return {
                "matched": result.matched_count,
                "modified": result.modified_count
            }
        except Exception as e:
            logger.error(f"Error updating all users personal access: {e}")
            return {"matched": 0, "modified": 0}
    
    # Trial Reset Methods
    def reset_user_trial(self, user_id: int) -> bool:
        try:
            result = self.users.update_one(
                {"user_id": user_id},
                {"$set": {"trial_attacks_used": 0, "trial_completed": False}}
            )
            if result.modified_count > 0:
                logger.info(f"Reset trial for user {user_id}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error resetting trial for user {user_id}: {e}")
            return False

    def reset_all_users_trial(self) -> Dict:
        try:
            result = self.users.update_many(
                {},
                {"$set": {"trial_attacks_used": 0, "trial_completed": False}}
            )
            logger.info(f"Reset trial for {result.modified_count} users")
            return {"matched": result.matched_count, "modified": result.modified_count}
        except Exception as e:
            logger.error(f"Error resetting all users trial: {e}")
            return {"matched": 0, "modified": 0}

    def get_trial_users(self) -> List[Dict]:
        try:
            users = list(self.users.find({
                "$or": [{"trial_attacks_used": {"$gt": 0}}, {"trial_completed": True}],
                "user_id": {"$ne": None, "$exists": True}
            }))
            for user in users:
                if user.get("created_at"):
                    user["created_at"] = make_aware(user["created_at"])
                if user.get("approved_at"):
                    user["approved_at"] = make_aware(user["approved_at"])
                if user.get("expires_at"):
                    user["expires_at"] = make_aware(user["expires_at"])
            return users
        except Exception as e:
            logger.error(f"Error getting trial users: {e}")
            return []
    
    # Reseller Balance Methods
    def get_reseller_balance(self, user_id: int) -> float:
        try:
            reseller = self.resellers.find_one({"user_id": user_id})
            return reseller.get("balance", 0) if reseller else 0
        except Exception as e:
            logger.error(f"Error getting reseller balance: {e}")
            return 0

    def add_reseller_balance(self, user_id: int, amount: float) -> bool:
        try:
            result = self.resellers.update_one(
                {"user_id": user_id},
                {"$inc": {"balance": amount}, "$set": {"updated_at": get_current_time()}}
            )
            logger.info(f"Added ₹{amount} to reseller {user_id}")
            return result.modified_count > 0
        except Exception as e:
            logger.error(f"Error adding reseller balance: {e}")
            return False

    def deduct_reseller_balance(self, user_id: int, amount: float) -> bool:
        try:
            current_balance = self.get_reseller_balance(user_id)
            if current_balance < amount:
                return False
            
            result = self.resellers.update_one(
                {"user_id": user_id},
                {"$inc": {"balance": -amount}, "$set": {"updated_at": get_current_time()}}
            )
            logger.info(f"Deducted ₹{amount} from reseller {user_id}")
            return result.modified_count > 0
        except Exception as e:
            logger.error(f"Error deducting reseller balance: {e}")
            return False

    def set_reseller_expiry(self, user_id: int, days: int) -> bool:
        try:
            expires_at = get_current_time() + timedelta(days=days)
            result = self.resellers.update_one(
                {"user_id": user_id},
                {"$set": {"expires_at": expires_at}}
            )
            logger.info(f"Reseller {user_id} expiry set to {expires_at}")
            return result.modified_count > 0
        except Exception as e:
            logger.error(f"Error setting reseller expiry: {e}")
            return False

    def check_reseller_expiry(self, user_id: int) -> bool:
        try:
            reseller = self.resellers.find_one({"user_id": user_id})
            if not reseller:
                return True
            
            expires_at = reseller.get("expires_at")
            if expires_at:
                expires_at = make_aware(expires_at)
                if expires_at < get_current_time():
                    self.remove_reseller(user_id)
                    return True
            return False
        except Exception as e:
            logger.error(f"Error checking reseller expiry: {e}")
            return True

    def get_key_price(self, days: int) -> float:
        prices = {
            1: 100,    # 1 day - ₹100
            7: 600,    # 7 days - ₹600
            30: 2000,  # 30 days - ₹2000
            90: 5000,  # 90 days - ₹5000
            365: 15000 # 365 days - ₹15000
        }
        
        if days in prices:
            return prices[days]
        else:
            return days * 100

    def get_trial_key_price(self) -> float:
        return 20.0

    def create_key_with_balance(self, days: int, reseller_id: int, reseller_name: str = None) -> Dict:
        try:
            price = self.get_key_price(days)
            balance = self.get_reseller_balance(reseller_id)
            
            if balance < price:
                return {"success": False, "error": f"Insufficient balance! Need ₹{price}, You have ₹{balance}"}
            
            if self.check_reseller_expiry(reseller_id):
                return {"success": False, "error": "Your reseller account has expired! Contact admin."}
            
            if not self.deduct_reseller_balance(reseller_id, price):
                return {"success": False, "error": "Failed to deduct balance"}
            
            key = self.create_key(days, reseller_id, reseller_name, is_trial=False)
            
            if key:
                self.log_reseller_transaction(reseller_id, "key_generated", -price, f"Generated {days} days key: {key}")
                
                return {
                    "success": True,
                    "key": key,
                    "days": days,
                    "price": price,
                    "balance_remaining": self.get_reseller_balance(reseller_id)
                }
            else:
                self.add_reseller_balance(reseller_id, price)
                return {"success": False, "error": "Failed to create key"}
                
        except Exception as e:
            logger.error(f"Error creating key with balance: {e}")
            return {"success": False, "error": str(e)}

    def create_trial_key_with_balance(self, hours: int, reseller_id: int, reseller_name: str = None) -> Dict:
        try:
            price = self.get_trial_key_price()
            balance = self.get_reseller_balance(reseller_id)
            
            if balance < price:
                return {"success": False, "error": f"Insufficient balance! Need ₹{price}, You have ₹{balance}"}
            
            if self.check_reseller_expiry(reseller_id):
                return {"success": False, "error": "Your reseller account has expired! Contact admin."}
            
            if not self.deduct_reseller_balance(reseller_id, price):
                return {"success": False, "error": "Failed to deduct balance"}
            
            key = self.create_trial_key(hours, reseller_id, reseller_name)
            
            if key:
                self.log_reseller_transaction(reseller_id, "trial_key_generated", -price, f"Generated trial key: {key}")
                
                return {
                    "success": True,
                    "key": key,
                    "price": price,
                    "balance_remaining": self.get_reseller_balance(reseller_id),
                    "hours": hours
                }
            else:
                self.add_reseller_balance(reseller_id, price)
                return {"success": False, "error": "Failed to create trial key"}
                
        except Exception as e:
            logger.error(f"Error creating trial key with balance: {e}")
            return {"success": False, "error": str(e)}

    def create_multiple_trial_keys_with_balance(self, count: int, hours: int, reseller_id: int, reseller_name: str = None) -> Dict:
        try:
            price_per_key = self.get_trial_key_price()
            total_price = price_per_key * count
            balance = self.get_reseller_balance(reseller_id)
            
            if balance < total_price:
                return {"success": False, "error": f"Insufficient balance! Need ₹{total_price}, You have ₹{balance}"}
            
            if self.check_reseller_expiry(reseller_id):
                return {"success": False, "error": "Your reseller account has expired! Contact admin."}
            
            keys = []
            for _ in range(count):
                key = self.create_trial_key(hours, reseller_id, reseller_name)
                if key:
                    keys.append(key)
            
            if keys:
                self.deduct_reseller_balance(reseller_id, total_price)
                self.log_reseller_transaction(reseller_id, "trial_keys_generated", -total_price, f"Generated {len(keys)} trial keys")
                
                return {
                    "success": True,
                    "keys": keys,
                    "count": len(keys),
                    "price_per_key": price_per_key,
                    "total_price": total_price,
                    "balance_remaining": self.get_reseller_balance(reseller_id),
                    "hours": hours
                }
            else:
                return {"success": False, "error": "Failed to create trial keys"}
                
        except Exception as e:
            logger.error(f"Error creating multiple trial keys with balance: {e}")
            return {"success": False, "error": str(e)}

    def log_reseller_transaction(self, reseller_id: int, trans_type: str, amount: float, description: str):
        try:
            transaction = {
                "reseller_id": reseller_id,
                "type": trans_type,
                "amount": amount,
                "description": description,
                "balance_after": self.get_reseller_balance(reseller_id),
                "timestamp": get_current_time()
            }
            self.reseller_transactions.insert_one(transaction)
            logger.info(f"Transaction logged for reseller {reseller_id}: {trans_type} ₹{amount}")
        except Exception as e:
            logger.error(f"Error logging transaction: {e}")

    def get_reseller_transactions(self, reseller_id: int, limit: int = 20) -> List[Dict]:
        try:
            transactions = list(self.reseller_transactions.find(
                {"reseller_id": reseller_id}
            ).sort("timestamp", -1).limit(limit))
            for t in transactions:
                if t.get("timestamp"):
                    t["timestamp"] = make_aware(t["timestamp"])
            return transactions
        except Exception as e:
            logger.error(f"Error getting transactions: {e}")
            return []

    def get_reseller_stats(self, reseller_id: int) -> Dict:
        try:
            reseller = self.resellers.find_one({"user_id": reseller_id})
            if not reseller:
                return {}
            
            total_keys = self.keys.count_documents({"created_by": reseller_id, "is_trial": False})
            redeemed_keys = self.keys.count_documents({"created_by": reseller_id, "is_redeemed": True, "is_trial": False})
            
            total_earned = 0
            keys = self.keys.find({"created_by": reseller_id, "is_trial": False})
            for key in keys:
                if key.get("days"):
                    total_earned += self.get_key_price(key["days"])
            
            trial_keys = self.keys.count_documents({"created_by": reseller_id, "is_trial": True})
            trial_redeemed = self.keys.count_documents({"created_by": reseller_id, "is_redeemed": True, "is_trial": True})
            total_trial_spent = trial_keys * self.get_trial_key_price()
            
            return {
                "balance": reseller.get("balance", 0),
                "total_keys": total_keys,
                "redeemed_keys": redeemed_keys,
                "total_earned": total_earned,
                "trial_keys": trial_keys,
                "trial_redeemed": trial_redeemed,
                "total_trial_spent": total_trial_spent,
                "expires_at": reseller.get("expires_at")
            }
        except Exception as e:
            logger.error(f"Error getting reseller stats: {e}")
            return {}

    def update_all_reseller_expiry(self):
        try:
            current_time = get_current_time()
            expired_resellers = self.resellers.find({"expires_at": {"$lt": current_time}})
            
            removed_count = 0
            for reseller in expired_resellers:
                self.remove_reseller(reseller["user_id"])
                removed_count += 1
                logger.info(f"Removed expired reseller: {reseller['user_id']}")
            
            return removed_count
        except Exception as e:
            logger.error(f"Error updating reseller expiry: {e}")
            return 0
    
    # User methods
    def get_user(self, user_id: int) -> Optional[Dict]:
        user = self.users.find_one({"user_id": user_id})
        if user:
            if user.get("created_at"):
                user["created_at"] = make_aware(user["created_at"])
            if user.get("approved_at"):
                user["approved_at"] = make_aware(user["approved_at"])
            if user.get("expires_at"):
                user["expires_at"] = make_aware(user["expires_at"])
            if "can_use_personal" not in user:
                user["can_use_personal"] = False
            if "trial_attacks_used" not in user:
                user["trial_attacks_used"] = 0
            if "trial_completed" not in user:
                user["trial_completed"] = False
        return user
    
    def create_user(self, user_id: int, username: str = None) -> Dict:
        existing_user = self.get_user(user_id)
        if existing_user:
            return existing_user
        
        global_personal = self.get_global_personal_access()
        
        user_data = {
            "user_id": user_id,
            "username": username,
            "approved": False,
            "approved_at": None,
            "expires_at": None,
            "total_attacks": 0,
            "created_at": get_current_time(),
            "is_banned": False,
            "is_reseller": False,
            "redeemed_key": None,
            "key_used_at": None,
            "can_use_personal": global_personal,
            "is_trial": False,
            "trial_attacks_used": 0,
            "trial_completed": False
        }
        try:
            self.users.insert_one(user_data)
            logger.info(f"Created new user: {user_id} with personal access: {global_personal}")
        except pymongo.errors.DuplicateKeyError:
            user_data = self.get_user(user_id)
            logger.info(f"User {user_id} already exists")
        except Exception as e:
            logger.error(f"Error creating user: {e}")
        return user_data
    
    def approve_user(self, user_id: int, days: int, approved_by: int = None, key: str = None, is_trial: bool = False) -> bool:
        try:
            current_time = get_current_time()
            expires_at = current_time + timedelta(days=days)
            
            user = self.get_user(user_id)
            if not user:
                self.create_user(user_id)
            
            update_data = {
                "approved": True,
                "approved_at": current_time,
                "expires_at": expires_at,
                "approved_by": approved_by,
                "is_trial": is_trial,
                "trial_completed": True
            }
            
            if key:
                update_data["redeemed_key"] = key
                update_data["key_used_at"] = current_time
            
            result = self.users.update_one(
                {"user_id": user_id},
                {"$set": update_data},
                upsert=True
            )
            
            logger.info(f"User {user_id} approved for {days} days")
            return True
        except Exception as e:
            logger.error(f"Error in approve_user: {e}")
            return False
    
    def disapprove_user(self, user_id: int) -> bool:
        result = self.users.update_one(
            {"user_id": user_id},
            {"$set": {"approved": False, "expires_at": None}}
        )
        return result.modified_count > 0
    
    def revoke_user_by_key(self, key: str) -> bool:
        try:
            user = self.users.find_one({"redeemed_key": key})
            if user:
                result = self.users.update_one(
                    {"redeemed_key": key},
                    {"$set": {"approved": False, "expires_at": None, "redeemed_key": None, "key_used_at": None, "is_trial": False}}
                )
                logger.info(f"User {user['user_id']} access revoked")
                return True
            return False
        except Exception as e:
            logger.error(f"Error revoking user: {e}")
            return False
    
    def check_and_revoke_expired_users(self) -> int:
        try:
            current_time = get_current_time()
            expired_users = self.users.find({"approved": True, "expires_at": {"$lt": current_time}})
            
            revoked_count = 0
            for user in expired_users:
                self.disapprove_user(user["user_id"])
                revoked_count += 1
                logger.info(f"User {user['user_id']} automatically revoked due to expiry")
            
            return revoked_count
        except Exception as e:
            logger.error(f"Error checking expired users: {e}")
            return 0
    
    # Attack logging
    def log_attack(self, user_id: int, ip: str, port: int, duration: int, status: str, response: str = None):
        attack_data = {
            "_id": str(uuid.uuid4()),
            "user_id": user_id,
            "ip": ip,
            "port": port,
            "duration": duration,
            "status": status,
            "response": response[:500] if response else None,
            "timestamp": get_current_time(),
            "attack_id": None
        }
        try:
            self.attacks.insert_one(attack_data)
            self.users.update_one({"user_id": user_id}, {"$inc": {"total_attacks": 1}})
            logger.info(f"Logged attack for user {user_id}: {status}")
            return attack_data["_id"]
        except Exception as e:
            logger.error(f"Failed to log attack: {e}")
            return None
    
    def update_attack_id(self, attack_log_id: str, attack_id: str):
        try:
            self.attacks.update_one({"_id": attack_log_id}, {"$set": {"attack_id": attack_id}})
        except Exception as e:
            logger.error(f"Failed to update attack ID: {e}")
    
    def get_user_attack_stats(self, user_id: int) -> Dict:
        total_attacks = self.attacks.count_documents({"user_id": user_id})
        successful_attacks = self.attacks.count_documents({"user_id": user_id, "status": "success"})
        failed_attacks = self.attacks.count_documents({"user_id": user_id, "status": "failed"})
        
        recent_attacks = list(self.attacks.find({"user_id": user_id}).sort("timestamp", -1).limit(10))
        for attack in recent_attacks:
            if attack.get("timestamp"):
                attack["timestamp"] = make_aware(attack["timestamp"])
        
        return {"total": total_attacks, "successful": successful_attacks, "failed": failed_attacks, "recent": recent_attacks}
    
    # Trial tracking methods
    def get_user_trial_attacks_used(self, user_id: int) -> int:
        try:
            user = self.get_user(user_id)
            return user.get("trial_attacks_used", 0) if user else 0
        except Exception as e:
            logger.error(f"Error getting trial attacks used: {e}")
            return 0
    
    def increment_trial_attacks_used(self, user_id: int) -> int:
        try:
            self.users.update_one({"user_id": user_id}, {"$inc": {"trial_attacks_used": 1}})
            user = self.get_user(user_id)
            return user.get("trial_attacks_used", 0) if user else 0
        except Exception as e:
            logger.error(f"Error incrementing trial attacks used: {e}")
            return 0
    
    def set_trial_completed(self, user_id: int) -> bool:
        try:
            result = self.users.update_one({"user_id": user_id}, {"$set": {"trial_completed": True}})
            logger.info(f"User {user_id} trial marked as completed")
            return result.modified_count > 0
        except Exception as e:
            logger.error(f"Error setting trial completed: {e}")
            return False
    
    def is_trial_completed(self, user_id: int) -> bool:
        try:
            user = self.get_user(user_id)
            return user.get("trial_completed", False) if user else False
        except Exception as e:
            logger.error(f"Error checking trial completed: {e}")
            return False
    
    # Key management methods
    def create_trial_key(self, hours: int, created_by: int = None, created_by_name: str = None) -> Optional[str]:
        try:
            key = f"TRIAL_{generate_key(8)}"
            current_time = get_current_time()
            expires_at = current_time + timedelta(hours=hours)
            
            key_data = {
                "key": key, "type": "trial", "hours": hours,
                "created_by": created_by, "created_by_name": created_by_name,
                "created_at": current_time, "expires_at": expires_at,
                "is_redeemed": False, "redeemed_by": None, "redeemed_by_name": None,
                "redeemed_at": None, "is_trial": True
            }
            self.keys.insert_one(key_data)
            logger.info(f"Trial key created: {key}")
            return key
        except Exception as e:
            logger.error(f"Error creating trial key: {e}")
            return None
    
    def create_key(self, days: int, created_by: int, created_by_name: str = None, is_trial: bool = False) -> Optional[str]:
        if is_trial:
            return self.create_trial_key(self.trial_duration_hours, created_by, created_by_name)
        
        key = generate_key()
        current_time = get_current_time()
        expires_at = current_time + timedelta(days=days)
        
        key_data = {
            "key": key, "days": days, "created_by": created_by,
            "created_by_name": created_by_name, "created_at": current_time,
            "expires_at": expires_at, "is_redeemed": False,
            "redeemed_by": None, "redeemed_by_name": None,
            "redeemed_at": None, "is_trial": False
        }
        self.keys.insert_one(key_data)
        logger.info(f"Key created: {key}")
        return key
    
    def delete_key(self, key: str) -> bool:
        try:
            self.revoke_user_by_key(key)
            result = self.keys.delete_one({"key": key})
            logger.info(f"Key deleted: {key}")
            return result.deleted_count > 0
        except Exception as e:
            logger.error(f"Error deleting key: {e}")
            return False
    
    def delete_expired_keys(self) -> int:
        try:
            current_time = get_current_time()
            expired_redeemed_keys = self.keys.find({"is_redeemed": True, "expires_at": {"$lt": current_time}})
            for key_data in expired_redeemed_keys:
                self.revoke_user_by_key(key_data["key"])
            
            result = self.keys.delete_many({"expires_at": {"$lt": current_time}})
            if result.deleted_count > 0:
                logger.info(f"Deleted {result.deleted_count} expired keys")
            return result.deleted_count
        except Exception as e:
            logger.error(f"Error deleting expired keys: {e}")
            return 0
    
    def redeem_key(self, key: str, user_id: int, username: str = None, trial_hours: int = 6) -> Dict:
        try:
            current_time = get_current_time()
            key_data = self.keys.find_one({"key": key})
            
            if not key_data:
                return {"success": False, "error": "❌ Invalid key!"}
            
            if key_data.get("is_redeemed", False):
                return {"success": False, "error": "❌ Key already used!"}
            
            expires_at = key_data.get("expires_at")
            if expires_at:
                expires_at = make_aware(expires_at)
                if expires_at <= current_time:
                    return {"success": False, "error": f"❌ Key has expired!"}
            
            is_trial = key_data.get("is_trial", False)
            if is_trial:
                days = trial_hours / 24
            else:
                days = key_data.get("days", 0)
            
            user = self.get_user(user_id)
            if not user:
                self.create_user(user_id, username)
            
            if user and user.get("approved", False):
                user_expires_at = user.get("expires_at")
                if user_expires_at:
                    user_expires_at = make_aware(user_expires_at)
                    if user_expires_at > current_time:
                        days_left = (user_expires_at - current_time).days
                        return {"success": False, "error": f"❌ Your account is already active! Expires in {days_left} days."}
            
            approval_result = self.approve_user(user_id, days, key_data.get("created_by"), key, is_trial)
            
            if approval_result:
                self.keys.update_one({"key": key}, {"$set": {"is_redeemed": True, "redeemed_by": user_id, "redeemed_by_name": username, "redeemed_at": current_time}})
                
                creator_id = key_data.get("created_by")
                if not is_trial and self.is_reseller(creator_id):
                    self.increment_reseller_approved(creator_id)
                
                return {"success": True, "days": days, "created_by": key_data.get("created_by_name", key_data.get("created_by")), "is_trial": is_trial, "hours": trial_hours if is_trial else None}
            else:
                return {"success": False, "error": "❌ Failed to approve user."}
        except Exception as e:
            logger.error(f"Error redeeming key: {e}")
            return {"success": False, "error": f"❌ System error: {str(e)}"}
    
    def get_keys(self, created_by: int = None, show_all: bool = False, include_trial: bool = True) -> List[Dict]:
        try:
            if show_all:
                query = {}
            elif created_by:
                query = {"created_by": created_by}
            else:
                query = {}
            
            if not include_trial:
                query["is_trial"] = {"$ne": True}
            
            keys = list(self.keys.find(query).sort("created_at", -1))
            for key in keys:
                if key.get("created_at"):
                    key["created_at"] = make_aware(key["created_at"])
                if key.get("redeemed_at"):
                    key["redeemed_at"] = make_aware(key["redeemed_at"])
                if key.get("expires_at"):
                    key["expires_at"] = make_aware(key["expires_at"])
            return keys
        except Exception as e:
            logger.error(f"Error getting keys: {e}")
            return []
    
    def get_key_stats(self) -> Dict:
        try:
            current_time = get_current_time()
            return {
                "total": self.keys.count_documents({}),
                "redeemed": self.keys.count_documents({"is_redeemed": True}),
                "unused": self.keys.count_documents({"is_redeemed": False, "expires_at": {"$gt": current_time}}),
                "expired": self.keys.count_documents({"is_redeemed": False, "expires_at": {"$lte": current_time}}),
                "trial": self.keys.count_documents({"is_trial": True})
            }
        except Exception as e:
            logger.error(f"Error getting key stats: {e}")
            return {"total": 0, "redeemed": 0, "unused": 0, "expired": 0, "trial": 0}
    
    # User listing methods
    def get_all_users(self) -> List[Dict]:
        users = list(self.users.find({"user_id": {"$ne": None, "$exists": True}}))
        for user in users:
            if user.get("created_at"):
                user["created_at"] = make_aware(user["created_at"])
            if user.get("approved_at"):
                user["approved_at"] = make_aware(user["approved_at"])
            if user.get("expires_at"):
                user["expires_at"] = make_aware(user["expires_at"])
            if "trial_attacks_used" not in user:
                user["trial_attacks_used"] = 0
            if "trial_completed" not in user:
                user["trial_completed"] = False
        return users
    
    def get_approved_users(self) -> List[Dict]:
        users = list(self.users.find({"approved": True, "is_banned": False, "user_id": {"$ne": None}}))
        for user in users:
            if user.get("created_at"):
                user["created_at"] = make_aware(user["created_at"])
            if user.get("approved_at"):
                user["approved_at"] = make_aware(user["approved_at"])
            if user.get("expires_at"):
                user["expires_at"] = make_aware(user["expires_at"])
        return users
    
    # Personal user methods
    def add_personal_user(self, user_id: int) -> bool:
        try:
            result = self.users.update_one({"user_id": user_id}, {"$set": {"can_use_personal": True}})
            logger.info(f"Added personal user: {user_id}")
            return result.modified_count > 0
        except Exception as e:
            logger.error(f"Error adding personal user: {e}")
            return False
    
    def remove_personal_user(self, user_id: int) -> bool:
        try:
            result = self.users.update_one({"user_id": user_id}, {"$set": {"can_use_personal": False}})
            logger.info(f"Removed personal user: {user_id}")
            return result.modified_count > 0
        except Exception as e:
            logger.error(f"Error removing personal user: {e}")
            return False
    
    def can_use_personal(self, user_id: int) -> bool:
        user = self.get_user(user_id)
        return user.get("can_use_personal", False) if user else False
    
    def get_personal_users(self) -> List[Dict]:
        users = list(self.users.find({"can_use_personal": True, "user_id": {"$ne": None}}))
        for user in users:
            if user.get("created_at"):
                user["created_at"] = make_aware(user["created_at"])
            if user.get("approved_at"):
                user["approved_at"] = make_aware(user["approved_at"])
            if user.get("expires_at"):
                user["expires_at"] = make_aware(user["expires_at"])
        return users
    
    # Reseller methods
    def add_reseller(self, user_id: int, username: str = None, created_by: int = None) -> bool:
        try:
            user = self.get_user(user_id)
            if not user:
                self.create_user(user_id, username)
            
            self.users.update_one({"user_id": user_id}, {"$set": {"is_reseller": True}})
            
            reseller_data = {
                "user_id": user_id, "username": username, "created_by": created_by,
                "created_at": get_current_time(), "total_approved": 0, "total_keys_generated": 0,
                "balance": 0, "expires_at": None
            }
            self.resellers.update_one({"user_id": user_id}, {"$set": reseller_data}, upsert=True)
            logger.info(f"Added reseller: {user_id}")
            return True
        except Exception as e:
            logger.error(f"Error adding reseller: {e}")
            return False
    
    def remove_reseller(self, user_id: int) -> bool:
        try:
            self.users.update_one({"user_id": user_id}, {"$set": {"is_reseller": False}})
            result = self.resellers.delete_one({"user_id": user_id})
            logger.info(f"Removed reseller: {user_id}")
            return result.deleted_count > 0
        except Exception as e:
            logger.error(f"Error removing reseller: {e}")
            return False
    
    def get_resellers(self) -> List[Dict]:
        return list(self.resellers.find())
    
    def is_reseller(self, user_id: int) -> bool:
        user = self.users.find_one({"user_id": user_id})
        return user.get("is_reseller", False) if user else False
    
    def increment_reseller_approved(self, reseller_id: int):
        self.resellers.update_one({"user_id": reseller_id}, {"$inc": {"total_approved": 1}})
    
    def increment_reseller_keys(self, reseller_id: int):
        self.resellers.update_one({"user_id": reseller_id}, {"$inc": {"total_keys_generated": 1}})
    
    # Group management methods
    def add_allowed_group(self, group_id: int, group_name: str = None, added_by: int = None) -> bool:
        try:
            group_data = {"group_id": group_id, "group_name": group_name, "added_by": added_by, "added_at": get_current_time()}
            self.allowed_groups.update_one({"group_id": group_id}, {"$set": group_data}, upsert=True)
            logger.info(f"Added allowed group: {group_id}")
            return True
        except Exception as e:
            logger.error(f"Error adding allowed group: {e}")
            return False
    
    def remove_allowed_group(self, group_id: int) -> bool:
        try:
            result = self.allowed_groups.delete_one({"group_id": group_id})
            logger.info(f"Removed allowed group: {group_id}")
            return result.deleted_count > 0
        except Exception as e:
            logger.error(f"Error removing allowed group: {e}")
            return False
    
    def get_allowed_groups(self) -> List[Dict]:
        return list(self.allowed_groups.find())
    
    def is_group_allowed(self, group_id: int) -> bool:
        return self.allowed_groups.find_one({"group_id": group_id}) is not None
    
    # Broadcast history methods
    def save_broadcast(self, message: str, sent_by: int, sent_by_name: str, success_count: int, fail_count: int):
        try:
            broadcast_data = {
                "message": message[:1000], "sent_by": sent_by, "sent_by_name": sent_by_name,
                "success_count": success_count, "fail_count": fail_count,
                "total_recipients": success_count + fail_count, "timestamp": get_current_time()
            }
            self.broadcast_history.insert_one(broadcast_data)
            return True
        except Exception as e:
            logger.error(f"Error saving broadcast: {e}")
            return False
    
    def get_broadcast_history(self, limit: int = 10) -> List[Dict]:
        try:
            broadcasts = list(self.broadcast_history.find().sort("timestamp", -1).limit(limit))
            for broadcast in broadcasts:
                if broadcast.get("timestamp"):
                    broadcast["timestamp"] = make_aware(broadcast["timestamp"])
            return broadcasts
        except Exception as e:
            logger.error(f"Error getting broadcast history: {e}")
            return []
    
    # Hosted bot methods
    def get_hosted_bots(self) -> List[Dict]:
        try:
            bots = list(self.hosted_bots.find().sort("created_at", -1))
            for bot in bots:
                if bot.get("created_at"):
                    bot["created_at"] = make_aware(bot["created_at"])
                if bot.get("last_active"):
                    bot["last_active"] = make_aware(bot["last_active"]) if bot.get("last_active") else None
            return bots
        except Exception as e:
            logger.error(f"Error getting hosted bots: {e}")
            return []
    
    def get_hosted_bot(self, bot_token: str) -> Optional[Dict]:
        try:
            bot = self.hosted_bots.find_one({"bot_token": bot_token})
            if bot:
                if bot.get("created_at"):
                    bot["created_at"] = make_aware(bot["created_at"])
                if bot.get("last_active"):
                    bot["last_active"] = make_aware(bot["last_active"]) if bot.get("last_active") else None
            return bot
        except Exception as e:
            logger.error(f"Error getting hosted bot: {e}")
            return None
    
    def add_hosted_bot(self, bot_token: str, owner_id: int, owner_name: str = None, bot_name: str = None) -> bool:
        try:
            bot_data = {
                "bot_token": bot_token, "owner_id": owner_id, "owner_name": owner_name,
                "bot_name": bot_name, "status": "active", "created_at": get_current_time(),
                "last_active": get_current_time(), "total_commands": 0, "is_running": True
            }
            self.hosted_bots.update_one({"bot_token": bot_token}, {"$set": bot_data}, upsert=True)
            logger.info(f"Hosted bot added: {bot_name}")
            return True
        except Exception as e:
            logger.error(f"Error adding hosted bot: {e}")
            return False
    
    def update_hosted_bot_status(self, bot_token: str, status: str, is_running: bool = None) -> bool:
        try:
            update_data = {"status": status, "last_active": get_current_time()}
            if is_running is not None:
                update_data["is_running"] = is_running
            result = self.hosted_bots.update_one({"bot_token": bot_token}, {"$set": update_data})
            return result.modified_count > 0
        except Exception as e:
            logger.error(f"Error updating hosted bot: {e}")
            return False
    
    def remove_hosted_bot(self, bot_token: str) -> bool:
        try:
            result = self.hosted_bots.delete_one({"bot_token": bot_token})
            logger.info(f"Hosted bot removed: {bot_token}")
            return result.deleted_count > 0
        except Exception as e:
            logger.error(f"Error removing hosted bot: {e}")
            return False
    
    def get_user_hosted_bots(self, owner_id: int) -> List[Dict]:
        try:
            bots = list(self.hosted_bots.find({"owner_id": owner_id}).sort("created_at", -1))
            for bot in bots:
                if bot.get("created_at"):
                    bot["created_at"] = make_aware(bot["created_at"])
                if bot.get("last_active"):
                    bot["last_active"] = make_aware(bot["last_active"]) if bot.get("last_active") else None
            return bots
        except Exception as e:
            logger.error(f"Error getting user hosted bots: {e}")
            return []
    
    # APK Management Methods
    def get_active_apk(self) -> Optional[Dict]:
        """Get the currently active APK file"""
        try:
            apk = self.apk_files.find_one({"is_active": True})
            if apk and apk.get("uploaded_at"):
                apk["uploaded_at"] = make_aware(apk["uploaded_at"])
            return apk
        except Exception as e:
            logger.error(f"Error getting active APK: {e}")
            return None
    
    def get_all_apks(self, include_inactive: bool = True) -> List[Dict]:
        """Get all APK files"""
        try:
            if include_inactive:
                apks = list(self.apk_files.find().sort("uploaded_at", -1))
            else:
                apks = list(self.apk_files.find({"is_active": True}).sort("uploaded_at", -1))
            for apk in apks:
                if apk.get("uploaded_at"):
                    apk["uploaded_at"] = make_aware(apk["uploaded_at"])
            return apks
        except Exception as e:
            logger.error(f"Error getting all APKs: {e}")
            return []
    
    def upload_apk(self, file_name: str, file_id: str, file_size: int, uploaded_by: int, uploaded_by_name: str) -> bool:
        """Upload a new APK file to database"""
        try:
            # Check if file already exists
            existing = self.apk_files.find_one({"file_name": file_name})
            if existing:
                logger.warning(f"APK file {file_name} already exists")
                return False
            
            size_mb = file_size / (1024 * 1024)
            apk_data = {
                "file_name": file_name,
                "file_id": file_id,
                "file_size": file_size,
                "size_mb": round(size_mb, 2),
                "uploaded_by": uploaded_by,
                "uploaded_by_name": uploaded_by_name,
                "uploaded_at": get_current_time(),
                "is_active": False  # New uploads are inactive by default
            }
            self.apk_files.insert_one(apk_data)
            logger.info(f"APK file uploaded: {file_name} by {uploaded_by}")
            return True
        except Exception as e:
            logger.error(f"Error uploading APK: {e}")
            return False
    
    def delete_apk(self, file_name: str) -> bool:
        """Delete an APK file from database"""
        try:
            result = self.apk_files.delete_one({"file_name": file_name})
            if result.deleted_count > 0:
                logger.info(f"APK file deleted: {file_name}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error deleting APK: {e}")
            return False
    
    def set_active_apk(self, file_name: str) -> bool:
        """Set which APK is active for users to download"""
        try:
            # First, deactivate all APKs
            self.apk_files.update_many({}, {"$set": {"is_active": False}})
            
            # Then activate the selected one
            result = self.apk_files.update_one(
                {"file_name": file_name},
                {"$set": {"is_active": True, "activated_at": get_current_time()}}
            )
            if result.modified_count > 0:
                logger.info(f"Active APK set to: {file_name}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error setting active APK: {e}")
            return False
    
    def log_apk_download(self, user_id: int, username: str, apk_name: str, apk_id) -> bool:
        """Log APK download by user"""
        try:
            download_data = {
                "user_id": user_id,
                "username": username,
                "apk_name": apk_name,
                "apk_id": apk_id,
                "downloaded_at": get_current_time()
            }
            self.apk_downloads.insert_one(download_data)
            logger.info(f"APK download logged: {apk_name} by {user_id}")
            return True
        except Exception as e:
            logger.error(f"Error logging APK download: {e}")
            return False
    
    def get_apk_download_stats(self, apk_name: str = None) -> Dict:
        """Get download statistics for APK files"""
        try:
            if apk_name:
                total_downloads = self.apk_downloads.count_documents({"apk_name": apk_name})
                unique_downloads = len(self.apk_downloads.distinct("user_id", {"apk_name": apk_name}))
            else:
                total_downloads = self.apk_downloads.count_documents({})
                unique_downloads = len(self.apk_downloads.distinct("user_id"))
            
            return {
                "total_downloads": total_downloads,
                "unique_users": unique_downloads
            }
        except Exception as e:
            logger.error(f"Error getting APK download stats: {e}")
            return {"total_downloads": 0, "unique_users": 0}