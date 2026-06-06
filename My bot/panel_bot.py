#!/usr/bin/env python3
"""
Panel Bot - App Key Management System
Integrated with main bot, uses MongoDB
Commands: /genappkey, /appkeys, /applink, /appinfo, /apptime, /appused, /appreset, /appremove, /appdelete, /panelhelp
"""

import hashlib
import hmac
import json
import random
import string
import threading
import os
from datetime import datetime, timedelta
from flask import Flask, request, jsonify
from telegram import Update
from telegram.ext import ContextTypes, CommandHandler
from dotenv import load_dotenv

# Load environment
load_dotenv()

# Import MongoDB and config from main bot
from database import Database
from config import ADMIN_IDS, MASTER_OWNER_ID

# ========== DATABASE CONNECTION ==========
MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "Noah")

# Create database instance
db_instance = Database(MONGODB_URI, DATABASE_NAME, 24)
db = db_instance.db

# ========== CONFIGURATION ==========
NGROK_PORT = 5000
SECRET_KEY = "x7g@1L!8^zP4qT9kR2#yM3uE6$"

# ========== HELPER FUNCTIONS ==========

def get_ngrok_url():
    """Get ngrok public URL"""
    import requests
    try:
        response = requests.get('http://localhost:4040/api/tunnels', timeout=5)
        data = response.json()
        for tunnel in data['tunnels']:
            if tunnel['config']['addr'] == f'http://localhost:{NGROK_PORT}':
                return tunnel['public_url']
        return None
    except:
        return None

def format_time_remaining(expiry_timestamp):
    """Convert expiry timestamp to readable time remaining"""
    now = datetime.now().timestamp()
    remaining = expiry_timestamp - now
    
    if remaining <= 0:
        return "EXPIRED"
    
    days = int(remaining // 86400)
    hours = int((remaining % 86400) // 3600)
    minutes = int((remaining % 3600) // 60)
    seconds = int(remaining % 60)
    
    if days > 0:
        return f"{days}d {hours}h {minutes}m"
    elif hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"

def get_app_key_info(key):
    """Get complete app key information from MongoDB"""
    try:
        key_data = db.app_keys.find_one({"key": key})
        if not key_data:
            return None
        
        return {
            'key': key_data.get('key'),
            'duration': key_data.get('duration'),
            'expiry': key_data.get('expiry'),
            'expiry_date': datetime.fromtimestamp(key_data.get('expiry')).strftime('%Y-%m-%d %H:%M:%S'),
            'time_remaining': format_time_remaining(key_data.get('expiry')),
            'max_devices': key_data.get('max_devices', 1),
            'devices': key_data.get('devices', []),
            'used_count': key_data.get('used_count', 0),
            'status': key_data.get('status', 'active'),
            'created_by': key_data.get('created_by'),
            'created_at': key_data.get('created_at').strftime('%Y-%m-%d %H:%M:%S') if key_data.get('created_at') else 'N/A'
        }
    except Exception as e:
        print(f"Error getting app key info: {e}")
        return None

# ========== FLASK API SERVER ==========
flask_app = Flask(__name__)

@flask_app.route('/verify', methods=['POST'])
def verify_key():
    """API endpoint to verify app key"""
    data = request.json
    user_key = data.get('key')
    device_id = data.get('device_id')
    signature = data.get('sig')
    
    # Verify signature
    payload = f"{user_key}-{device_id}"
    expected_sig = hmac.new(SECRET_KEY.encode(), payload.encode(), hashlib.sha256).hexdigest()
    
    if signature != expected_sig:
        return jsonify({"status": False, "message": "Invalid signature"}), 401
    
    try:
        key_data = db.app_keys.find_one({"key": user_key})
        
        if not key_data:
            return jsonify({"status": False, "message": "Invalid key"}), 404
        
        expiry_ts = key_data.get('expiry')
        status = key_data.get('status', 'active')
        max_devices = key_data.get('max_devices', 1)
        devices = key_data.get('devices', [])
        used_count = key_data.get('used_count', 0)
        duration = key_data.get('duration')
        
        # Check if key is expired
        if expiry_ts < int(datetime.now().timestamp()):
            db.app_keys.update_one({"key": user_key}, {"$set": {"status": "expired"}})
            return jsonify({"status": False, "message": "Key expired"}), 400
        
        # Check if device already registered
        if device_id in devices:
            return jsonify({
                "status": True,
                "message": "✅ SHADOW AWAKENED",
                "expiry": expiry_ts,
                "duration": duration,
                "time_remaining": format_time_remaining(expiry_ts),
                "device_allowed": True,
                "used_count": used_count,
                "max_devices": max_devices
            })
        
        # Check if can add new device
        if used_count >= max_devices:
            return jsonify({
                "status": False, 
                "message": f"❌ Key already used on {max_devices} devices! Max limit reached."
            }), 400
        
        # Add new device
        devices.append(device_id)
        new_used_count = used_count + 1
        db.app_keys.update_one(
            {"key": user_key},
            {"$set": {"devices": devices, "used_count": new_used_count}}
        )
        
        return jsonify({
            "status": True,
            "message": "✅ SHADOW AWAKENED",
            "expiry": expiry_ts,
            "duration": duration,
            "time_remaining": format_time_remaining(expiry_ts),
            "device_allowed": True,
            "used_count": new_used_count,
            "max_devices": max_devices
        })
        
    except Exception as e:
        return jsonify({"status": False, "message": f"Error: {str(e)}"}), 500

@flask_app.route('/check/<key>', methods=['GET'])
def check_key(key):
    """API endpoint to check key status"""
    info = get_app_key_info(key)
    if not info:
        return jsonify({"status": False, "message": "Key not found"}), 404
    
    return jsonify({
        "status": True,
        "key": info['key'],
        "duration": info['duration'],
        "expiry_date": info['expiry_date'],
        "time_remaining": info['time_remaining'],
        "used_count": info['used_count'],
        "max_devices": info['max_devices'],
        "status": info['status']
    })

@flask_app.route('/', methods=['GET'])
def home():
    return jsonify({"status": "running", "message": "Shadow API is active"})

def run_flask():
    """Run Flask API server"""
    flask_app.run(host='0.0.0.0', port=NGROK_PORT, debug=False, use_reloader=False)

# ========== TELEGRAM COMMANDS ==========

async def panelhelp_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show all panel/app key management commands - /panelhelp"""
    user_id = update.effective_user.id
    
    # Check if user is admin or owner
    if user_id not in ADMIN_IDS and user_id != MASTER_OWNER_ID:
        await update.message.reply_text("❌ You are not authorized to view panel commands!")
        return
    
    help_text = """
🔑 **PANEL / APP KEY MANAGEMENT SYSTEM** 🔑

━━━━━━━━━━━━━━━━━━━━━━━
📌 **KEY GENERATION**
━━━━━━━━━━━━━━━━━━━━━━━

├ `/genappkey 1D 10` - Generate 1 Day key for 10 devices
├ `/genappkey 12H 5` - Generate 12 Hours key for 5 devices
├ `/genappkey 30M 2` - Generate 30 Minutes key for 2 devices

**Duration formats:**
• `D` = Days (1-365)
• `H` = Hours (1-720)
• `M` = Minutes (1-43200)

━━━━━━━━━━━━━━━━━━━━━━━
📋 **KEY MANAGEMENT**
━━━━━━━━━━━━━━━━━━━━━━━

├ `/appkeys` - List all app keys (last 20)
├ `/appinfo <KEY>` - Get full key details
├ `/apptime <KEY>` - Check remaining time only
├ `/appused <KEY>` - Check usage status
├ `/appreset <KEY>` - Reset all devices on key
├ `/appremove <KEY> <DEVICE_ID>` - Remove specific device
├ `/appdelete <KEY>` - Delete key permanently

━━━━━━━━━━━━━━━━━━━━━━━
🌐 **API INFORMATION**
━━━━━━━━━━━━━━━━━━━━━━━

├ `/applink` - Show API link and endpoints

**API Endpoints:**
• `POST /verify` - Verify key and register device
• `GET /check/<KEY>` - Check key status

━━━━━━━━━━━━━━━━━━━━━━━
📝 **EXAMPLES**
━━━━━━━━━━━━━━━━━━━━━━━
/genappkey 7D 20 # 7 days key for 20 devices
/genappkey 24H 50 # 24 hours key for 50 devices
/appinfo ABC-123-XYZ # Check key details
/apptime ABC-123-XYZ # Check remaining time
/appreset ABC-123-XYZ # Reset all devices
/appdelete ABC-123-XYZ # Delete key permanently


━━━━━━━━━━━━━━━━━━━━━━━
⚠️ **Powered by ALL IN ONE**
    """
    
    await update.message.reply_text(help_text, parse_mode='Markdown')

async def genappkey_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Generate app key - /genappkey 1D 10"""
    user_id = update.effective_user.id
    
    # Check if user is admin or owner
    if user_id not in ADMIN_IDS and user_id != MASTER_OWNER_ID:
        await update.message.reply_text("❌ You are not authorized to generate app keys!")
        return
    
    if len(context.args) != 2:
        await update.message.reply_text(
            "❌ **Usage:** `/genappkey <duration> <max_devices>`\n\n"
            "**Examples:**\n"
            "├ /genappkey 1D 10 - 1 Day key for 10 devices\n"
            "├ /genappkey 12H 5 - 12 Hours key for 5 devices\n"
            "└ /genappkey 30M 2 - 30 Minutes key for 2 devices\n\n"
            "**Durations:** D=Days, H=Hours, M=Minutes",
            parse_mode='Markdown'
        )
        return
    
    duration = context.args[0].upper()
    try:
        max_devices = int(context.args[1])
        if max_devices < 1 or max_devices > 100:
            await update.message.reply_text("❌ Max devices must be between 1 and 100!")
            return
    except:
        await update.message.reply_text("❌ Max devices must be a number!")
        return
    
    owner = update.effective_user.username or str(user_id)
    
    # Validate duration
    valid = False
    try:
        value = int(duration[:-1])
        if duration.endswith('D') and 1 <= value <= 365:
            valid = True
        elif duration.endswith('H') and 1 <= value <= 720:
            valid = True
        elif duration.endswith('M') and 1 <= value <= 43200:
            valid = True
    except:
        pass
    
    if not valid:
        await update.message.reply_text("❌ Invalid duration! Use: 1D, 12H, 30M")
        return
    
    # Generate unique key
    parts = []
    for _ in range(3):
        part = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
        parts.append(part)
    key = '-'.join(parts)
    
    # Calculate expiry
    now = datetime.now()
    if duration.endswith('D'):
        expiry = now + timedelta(days=int(duration[:-1]))
    elif duration.endswith('H'):
        expiry = now + timedelta(hours=int(duration[:-1]))
    else:
        expiry = now + timedelta(minutes=int(duration[:-1]))
    
    expiry_ts = int(expiry.timestamp())
    
    # Save to MongoDB
    app_key_data = {
        "key": key,
        "duration": duration,
        "expiry": expiry_ts,
        "expiry_date": expiry,
        "created_by": owner,
        "created_at": now,
        "max_devices": max_devices,
        "devices": [],
        "used_count": 0,
        "status": "active",
        "type": "app_key"
    }
    
    try:
        db.app_keys.insert_one(app_key_data)
        time_remaining = format_time_remaining(expiry_ts)
        
        await update.message.reply_text(
            f"✅ **APP KEY GENERATED!**\n\n"
            f"🔑 **Key:** `{key}`\n"
            f"⏱️ **Duration:** {duration}\n"
            f"📅 **Expires:** {expiry.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"⏰ **Time Remaining:** `{time_remaining}`\n"
            f"📱 **Max Devices:** {max_devices}\n\n"
            f"**Commands:**\n"
            f"├ /appinfo `{key}` - Full details\n"
            f"├ /apptime `{key}` - Check time\n"
            f"├ /appused `{key}` - Usage status\n"
            f"├ /appreset `{key}` - Reset devices\n"
            f"└ /appdelete `{key}` - Delete key",
            parse_mode='Markdown'
        )
    except Exception as e:
        await update.message.reply_text(f"❌ Failed to generate key: {str(e)}")

async def appkeys_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """List all app keys - /appkeys"""
    user_id = update.effective_user.id
    
    if user_id not in ADMIN_IDS and user_id != MASTER_OWNER_ID:
        await update.message.reply_text("❌ You are not authorized!")
        return
    
    try:
        keys = list(db.app_keys.find({}).sort("created_at", -1).limit(20))
    except:
        keys = []
    
    if not keys:
        await update.message.reply_text("📭 No app keys found.")
        return
    
    message = "📋 **APP KEYS LIST**\n\n"
    for key in keys:
        expiry_ts = key.get('expiry', 0)
        time_left = format_time_remaining(expiry_ts)
        used_count = key.get('used_count', 0)
        max_devices = key.get('max_devices', 1)
        
        if key.get('status') == 'active' and expiry_ts > datetime.now().timestamp():
            status_emoji = "🟢 ACTIVE"
        else:
            status_emoji = "🔴 EXPIRED"
        
        message += f"{status_emoji}\n"
        message += f"🔑 `{key['key']}`\n"
        message += f"   ⏰ {time_left} left | 📱 {used_count}/{max_devices} devices\n\n"
    
    await update.message.reply_text(message, parse_mode='Markdown')

async def applink_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show API link for app - /applink"""
    user_id = update.effective_user.id
    
    if user_id not in ADMIN_IDS and user_id != MASTER_OWNER_ID:
        await update.message.reply_text("❌ You are not authorized!")
        return
    
    ngrok_url = get_ngrok_url()
    if not ngrok_url:
        ngrok_url = "https://YOUR_NGROK_URL.ngrok-free.app"
    
    await update.message.reply_text(
        f"🌐 **APP API LINK**\n\n"
        f"**Verify Key:**\n"
        f"`{ngrok_url}/verify`\n\n"
        f"**Check Key:**\n"
        f"`{ngrok_url}/check/YOUR_KEY`\n\n"
        f"**Method:** POST\n"
        f"**Body:** `{{\"key\": \"KEY\", \"device_id\": \"DEVICE_ID\", \"sig\": \"HMAC\"}}`\n\n"
        f"**Secret Key:** `{SECRET_KEY}`",
        parse_mode='Markdown'
    )

async def appinfo_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Get full app key info - /appinfo KEY"""
    user_id = update.effective_user.id
    
    if user_id not in ADMIN_IDS and user_id != MASTER_OWNER_ID:
        await update.message.reply_text("❌ You are not authorized!")
        return
    
    if len(context.args) != 1:
        await update.message.reply_text("❌ Usage: /appinfo KEY")
        return
    
    key = context.args[0]
    info = get_app_key_info(key)
    
    if not info:
        await update.message.reply_text("❌ Key not found!")
        return
    
    device_list = "\n".join([f"   • `{d[:20]}...`" for d in info['devices']]) if info['devices'] else "   • No devices yet"
    status_emoji = "🟢" if info['status'] == 'active' else "🔴"
    
    await update.message.reply_text(
        f"🔑 **APP KEY DETAILS**\n\n"
        f"Key: `{info['key']}`\n"
        f"Duration: {info['duration']}\n"
        f"Status: {status_emoji} {info['status'].upper()}\n"
        f"Created by: {info['created_by']}\n"
        f"Created at: {info['created_at']}\n\n"
        f"⏰ **TIME INFORMATION**\n"
        f"Expires: {info['expiry_date']}\n"
        f"Time Remaining: `{info['time_remaining']}`\n\n"
        f"📱 **DEVICE INFO**\n"
        f"Used: {info['used_count']}/{info['max_devices']} devices\n"
        f"Devices:\n{device_list}\n\n"
        f"**Commands:**\n"
        f"/apptime {info['key']} - Check only time\n"
        f"/appreset {info['key']} - Reset all devices\n"
        f"/appdelete {info['key']} - Delete key permanently",
        parse_mode='Markdown'
    )

async def apptime_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show only time remaining - /apptime KEY"""
    user_id = update.effective_user.id
    
    if user_id not in ADMIN_IDS and user_id != MASTER_OWNER_ID:
        await update.message.reply_text("❌ You are not authorized!")
        return
    
    if len(context.args) != 1:
        await update.message.reply_text("❌ Usage: /apptime KEY")
        return
    
    key = context.args[0]
    info = get_app_key_info(key)
    
    if not info:
        await update.message.reply_text("❌ Key not found!")
        return
    
    if info['status'] == 'expired':
        await update.message.reply_text(f"🔑 Key `{key}`\n⏰ Status: **EXPIRED** ❌", parse_mode='Markdown')
    else:
        await update.message.reply_text(
            f"🔑 **Key:** `{key}`\n"
            f"⏰ **Time Remaining:** `{info['time_remaining']}`\n"
            f"📅 **Expires:** {info['expiry_date']}\n"
            f"📱 **Devices:** {info['used_count']}/{info['max_devices']}",
            parse_mode='Markdown'
        )

async def appused_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Check key usage - /appused KEY"""
    user_id = update.effective_user.id
    
    if user_id not in ADMIN_IDS and user_id != MASTER_OWNER_ID:
        await update.message.reply_text("❌ You are not authorized!")
        return
    
    if len(context.args) != 1:
        await update.message.reply_text("❌ Usage: /appused KEY")
        return
    
    key = context.args[0]
    info = get_app_key_info(key)
    
    if not info:
        await update.message.reply_text("❌ Key not found!")
        return
    
    if info['status'] == 'active':
        await update.message.reply_text(f"✅ Key `{key}` is **ACTIVE**\n⏰ {info['time_remaining']} remaining\n📱 Used on {info['used_count']}/{info['max_devices']} devices", parse_mode='Markdown')
    elif info['status'] == 'expired':
        await update.message.reply_text(f"❌ Key `{key}` is **EXPIRED**", parse_mode='Markdown')
    else:
        await update.message.reply_text(f"🔵 Key `{key}` is used on {info['used_count']} devices\n⏰ {info['time_remaining']} remaining", parse_mode='Markdown')

async def appreset_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Reset app key devices - /appreset KEY"""
    user_id = update.effective_user.id
    
    if user_id not in ADMIN_IDS and user_id != MASTER_OWNER_ID:
        await update.message.reply_text("❌ You are not authorized!")
        return
    
    if len(context.args) != 1:
        await update.message.reply_text("❌ Usage: /appreset KEY")
        return
    
    key = context.args[0]
    
    try:
        result = db.app_keys.update_one(
            {"key": key},
            {"$set": {"devices": [], "used_count": 0, "status": "active"}}
        )
        
        if result.modified_count > 0:
            await update.message.reply_text(f"✅ Key `{key}` has been reset! All devices removed. Can be used on new devices again.", parse_mode='Markdown')
        else:
            await update.message.reply_text("❌ Key not found!")
    except Exception as e:
        await update.message.reply_text(f"❌ Error: {str(e)}")

async def appremove_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Remove specific device from key - /appremove KEY DEVICE_ID"""
    user_id = update.effective_user.id
    
    if user_id not in ADMIN_IDS and user_id != MASTER_OWNER_ID:
        await update.message.reply_text("❌ You are not authorized!")
        return
    
    if len(context.args) != 2:
        await update.message.reply_text("❌ Usage: /appremove KEY DEVICE_ID")
        return
    
    key = context.args[0]
    device_to_remove = context.args[1]
    
    try:
        key_data = db.app_keys.find_one({"key": key})
        if not key_data:
            await update.message.reply_text("❌ Key not found!")
            return
        
        devices = key_data.get('devices', [])
        
        if device_to_remove in devices:
            devices.remove(device_to_remove)
            new_used_count = len(devices)
            db.app_keys.update_one(
                {"key": key},
                {"$set": {"devices": devices, "used_count": new_used_count}}
            )
            await update.message.reply_text(f"✅ Device `{device_to_remove[:20]}...` removed from key `{key}`", parse_mode='Markdown')
        else:
            await update.message.reply_text("❌ Device not found in this key!")
    except Exception as e:
        await update.message.reply_text(f"❌ Error: {str(e)}")

async def appdelete_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Delete app key permanently - /appdelete KEY"""
    user_id = update.effective_user.id
    
    if user_id not in ADMIN_IDS and user_id != MASTER_OWNER_ID:
        await update.message.reply_text("❌ You are not authorized!")
        return
    
    if len(context.args) != 1:
        await update.message.reply_text("❌ Usage: /appdelete KEY")
        return
    
    key = context.args[0]
    
    try:
        key_data = db.app_keys.find_one({"key": key})
        if not key_data:
            await update.message.reply_text("❌ Key not found!")
            return
        
        key_val = key_data.get('key')
        status = key_data.get('status')
        
        db.app_keys.delete_one({"key": key})
        
        await update.message.reply_text(
            f"✅ **KEY DELETED PERMANENTLY!**\n\n"
            f"🔑 **Key:** `{key_val}`\n"
            f"📊 **Previous Status:** {status}\n\n"
            f"⚠️ This key can no longer be used by anyone!",
            parse_mode='Markdown'
        )
    except Exception as e:
        await update.message.reply_text(f"❌ Error: {str(e)}")

# ========== FLASK START FUNCTION ==========

def start_panel_api():
    """Start the Flask API server in background thread"""
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    print(f"✅ Panel API Server running on port {NGROK_PORT}")
    
    ngrok_url = get_ngrok_url()
    if ngrok_url:
        print(f"✅ Panel Ngrok detected: {ngrok_url}")
    else:
        print("⚠️ Make sure ngrok is running: ngrok http 5000")
    
    return flask_thread

# ========== REGISTER COMMANDS ==========

def register_panel_commands(application):
    """Register all panel bot commands to the main application"""
    application.add_handler(CommandHandler("genappkey", genappkey_command))
    application.add_handler(CommandHandler("appkeys", appkeys_command))
    application.add_handler(CommandHandler("applink", applink_command))
    application.add_handler(CommandHandler("appinfo", appinfo_command))
    application.add_handler(CommandHandler("apptime", apptime_command))
    application.add_handler(CommandHandler("appused", appused_command))
    application.add_handler(CommandHandler("appreset", appreset_command))
    application.add_handler(CommandHandler("appremove", appremove_command))
    application.add_handler(CommandHandler("appdelete", appdelete_command))
    application.add_handler(CommandHandler("panelhelp", panelhelp_command))
    
    print("✅ Panel commands registered!")