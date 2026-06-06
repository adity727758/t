import telegram
from telegram.ext import Application, CommandHandler
import sqlite3
import datetime
import hashlib
import hmac
import requests
import json
import random
import string
import threading
from flask import Flask, request, jsonify
import os

# ========== CONFIGURATION ==========
BOT_TOKEN = "8641208496:AAEWdBZg6gP7g8i5QP_1GKZR-_BPunzmwPw"  # @BotFather se lein
NGROK_PORT = 5000
OWNER_ID = 6479495033  # Apna Telegram User ID dalen (for forwarding)

# Database setup
conn = sqlite3.connect('keys.db', check_same_thread=False)
cursor = conn.cursor()

# Create table if not exists
cursor.execute('''
    CREATE TABLE IF NOT EXISTS keys (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        key TEXT UNIQUE,
        duration TEXT,
        expiry INTEGER,
        created_by TEXT,
        created_at TEXT,
        max_devices INTEGER DEFAULT 1,
        devices TEXT DEFAULT '[]',
        used_count INTEGER DEFAULT 0,
        status TEXT DEFAULT 'active'
    )
''')
conn.commit()

SECRET_KEY = "x7g@1L!8^zP4qT9kR2#yM3uE6$"

# ========== HELPER FUNCTIONS ==========
def get_ngrok_url():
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
    now = datetime.datetime.now().timestamp()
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

def get_key_info(key):
    """Get complete key information"""
    cursor.execute("SELECT key, duration, expiry, max_devices, devices, used_count, status, created_by, created_at FROM keys WHERE key = ?", (key,))
    result = cursor.fetchone()
    
    if not result:
        return None
    
    key_val, duration, expiry_ts, max_devices, devices_str, used_count, status, created_by, created_at = result
    devices = json.loads(devices_str) if devices_str else []
    
    return {
        'key': key_val,
        'duration': duration,
        'expiry': expiry_ts,
        'expiry_date': datetime.datetime.fromtimestamp(expiry_ts).strftime('%Y-%m-%d %H:%M:%S'),
        'time_remaining': format_time_remaining(expiry_ts),
        'max_devices': max_devices,
        'devices': devices,
        'used_count': used_count,
        'status': status,
        'created_by': created_by,
        'created_at': created_at
    }

# ========== FLASK API SERVER ==========
flask_app = Flask(__name__)

@flask_app.route('/verify', methods=['POST'])
def verify_key():
    data = request.json
    user_key = data.get('key')
    device_id = data.get('device_id')
    signature = data.get('sig')
    
    # Verify signature
    payload = f"{user_key}-{device_id}"
    expected_sig = hmac.new(SECRET_KEY.encode(), payload.encode(), hashlib.sha256).hexdigest()
    
    if signature != expected_sig:
        return jsonify({"status": False, "message": "Invalid signature"}), 401
    
    cursor.execute("SELECT key, expiry, status, max_devices, devices, used_count, duration FROM keys WHERE key = ?", (user_key,))
    result = cursor.fetchone()
    
    if not result:
        return jsonify({"status": False, "message": "Invalid key"}), 404
    
    key_val, expiry_ts, status, max_devices, devices_str, used_count, duration = result
    
    # Check if key is expired
    if expiry_ts < int(datetime.datetime.now().timestamp()):
        cursor.execute("UPDATE keys SET status = 'expired' WHERE key = ?", (user_key,))
        conn.commit()
        return jsonify({"status": False, "message": "Key expired"}), 400
    
    # Parse existing devices
    try:
        devices = json.loads(devices_str) if devices_str else []
    except:
        devices = []
    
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
    cursor.execute("UPDATE keys SET devices = ?, used_count = ? WHERE key = ?",
                   (json.dumps(devices), new_used_count, user_key))
    conn.commit()
    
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

@flask_app.route('/check/<key>', methods=['GET'])
def check_key(key):
    """API endpoint to check key status"""
    info = get_key_info(key)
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
    flask_app.run(host='0.0.0.0', port=NGROK_PORT)

# ========== TELEGRAM BOT COMMANDS ==========
async def start_command(update, context):
    ngrok_url = get_ngrok_url()
    await update.message.reply_text(f"""
🔥 **SHADOW KEY BOT v5.0 - TIME REMAINING** 🔥

✅ **System Ready!**
🌐 **API URL:** `{ngrok_url}/verify`

**Commands:**
/genkey 1D 10 - 1 Day key for 10 devices
/genkey 12H 5 - 12 Hours key for 5 devices
/genkey 30M 2 - 30 Minutes key for 2 devices
/keys - Show all keys
/link - Show API link
/info KEY - Check key details with time remaining
/time KEY - Show only time remaining
/used KEY - Check key usage
/reset KEY - Reset key
/remove KEY DEVICE - Remove specific device
/delete KEY - Delete key permanently

**Features:**
✅ Shows remaining time for each key
✅ Real-time countdown
✅ Multi-device support
✅ Delete keys permanently

Owner: @Cool_Hkx
    """)

async def genkey_command(update, context):
    if len(context.args) != 2:
        await update.message.reply_text("❌ Usage: /genkey 1D 10\n/genkey 12H 5\n/genkey 30M 2")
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
    
    user = update.effective_user.username or update.effective_user.first_name
    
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
    
    # Generate key
    parts = []
    for _ in range(3):
        part = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
        parts.append(part)
    key = '-'.join(parts)
    
    # Calculate expiry
    now = datetime.datetime.now()
    if duration.endswith('D'):
        expiry = now + datetime.timedelta(days=int(duration[:-1]))
    elif duration.endswith('H'):
        expiry = now + datetime.timedelta(hours=int(duration[:-1]))
    else:
        expiry = now + datetime.timedelta(minutes=int(duration[:-1]))
    
    expiry_ts = int(expiry.timestamp())
    
    cursor.execute("INSERT INTO keys (key, duration, expiry, created_by, created_at, max_devices, devices, used_count, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (key, duration, expiry_ts, user, datetime.datetime.now().isoformat(), max_devices, '[]', 0, 'active'))
    conn.commit()
    
    time_remaining = format_time_remaining(expiry_ts)
    
    await update.message.reply_text(f"""
✅ **MULTI-DEVICE KEY GENERATED!**

🔑 **Key:** `{key}`
⏱️ **Duration:** {duration}
📅 **Expires:** {expiry.strftime('%Y-%m-%d %H:%M:%S')}
⏰ **Time Remaining:** `{time_remaining}`
📱 **Max Devices:** {max_devices}

**Check status:** `/info {key}`
**Check time:** `/time {key}`
**Delete key:** `/delete {key}`
    """)

async def keys_command(update, context):
    cursor.execute("SELECT key, duration, expiry, status, max_devices, used_count FROM keys ORDER BY id DESC LIMIT 20")
    keys = cursor.fetchall()
    
    if not keys:
        await update.message.reply_text("📭 No keys found.")
        return
    
    message = "📋 **MULTI-DEVICE KEYS:**\n\n"
    for k in keys:
        expiry_date = datetime.datetime.fromtimestamp(k[2]).strftime('%Y-%m-%d %H:%M')
        time_left = format_time_remaining(k[2])
        if k[3] == 'active':
            status_emoji = "🟢 ACTIVE"
        else:
            status_emoji = f"🔵 USED ({k[5]}/{k[4]} devices)" if k[3] == 'active' else "🔴 EXPIRED"
        message += f"{status_emoji}\n🔑 `{k[0]}`\n   ⏰ {time_left} left | 📱 {k[5]}/{k[4]} devices\n\n"
    
    await update.message.reply_text(message)

async def link_command(update, context):
    ngrok_url = get_ngrok_url()
    await update.message.reply_text(f"""
🌐 **API LINK:** 
`{ngrok_url}/verify`

**Test API:** 
`{ngrok_url}/check/YOUR_KEY`

**Copy this link and paste in app!**
    """)

async def info_command(update, context):
    if len(context.args) != 1:
        await update.message.reply_text("❌ Usage: /info KEY")
        return
    
    key = context.args[0]
    info = get_key_info(key)
    
    if not info:
        await update.message.reply_text("❌ Key not found!")
        return
    
    device_list = "\n".join([f"   • `{d[:20]}...`" for d in info['devices']]) if info['devices'] else "   • No devices yet"
    
    status_emoji = "🟢" if info['status'] == 'active' else "🔴"
    
    await update.message.reply_text(f"""
🔑 **KEY DETAILS**

Key: `{info['key']}`
Duration: {info['duration']}
Status: {status_emoji} {info['status'].upper()}
Created by: {info['created_by']}
Created at: {info['created_at']}

⏰ **TIME INFORMATION**
Expires: {info['expiry_date']}
Time Remaining: `{info['time_remaining']}`

📱 **DEVICE INFO**
Used: {info['used_count']}/{info['max_devices']} devices
Devices:
{device_list}

Commands:
/time {info['key']} - Check only time
/reset {info['key']} - Reset all devices
/delete {info['key']} - Delete key permanently
    """)

async def time_command(update, context):
    """Show only time remaining for a key"""
    if len(context.args) != 1:
        await update.message.reply_text("❌ Usage: /time KEY")
        return
    
    key = context.args[0]
    info = get_key_info(key)
    
    if not info:
        await update.message.reply_text("❌ Key not found!")
        return
    
    if info['status'] == 'expired':
        await update.message.reply_text(f"🔑 Key `{key}`\n⏰ Status: **EXPIRED** ❌")
    else:
        await update.message.reply_text(f"""
🔑 **Key:** `{key}`
⏰ **Time Remaining:** `{info['time_remaining']}`
📅 **Expires:** {info['expiry_date']}
📱 **Devices:** {info['used_count']}/{info['max_devices']}
        """)

async def used_command(update, context):
    if len(context.args) != 1:
        await update.message.reply_text("❌ Usage: /used KEY")
        return
    
    key = context.args[0]
    info = get_key_info(key)
    
    if not info:
        await update.message.reply_text("❌ Key not found!")
        return
    
    if info['status'] == 'active':
        await update.message.reply_text(f"✅ Key `{key}` is ACTIVE\n⏰ {info['time_remaining']} remaining\n📱 Used on {info['used_count']}/{info['max_devices']} devices")
    elif info['status'] == 'expired':
        await update.message.reply_text(f"❌ Key `{key}` is EXPIRED")
    else:
        await update.message.reply_text(f"🔵 Key `{key}` is USED on {info['used_count']} devices\n⏰ {info['time_remaining']} remaining")

async def reset_command(update, context):
    if len(context.args) != 1:
        await update.message.reply_text("❌ Usage: /reset KEY")
        return
    
    key = context.args[0]
    cursor.execute("UPDATE keys SET devices = '[]', used_count = 0, status = 'active' WHERE key = ?", (key,))
    conn.commit()
    
    await update.message.reply_text(f"✅ Key `{key}` has been reset! All devices removed. Can be used on new devices again.")

async def remove_command(update, context):
    if len(context.args) != 2:
        await update.message.reply_text("❌ Usage: /remove KEY DEVICE_ID")
        return
    
    key = context.args[0]
    device_to_remove = context.args[1]
    
    cursor.execute("SELECT devices, used_count FROM keys WHERE key = ?", (key,))
    result = cursor.fetchone()
    
    if not result:
        await update.message.reply_text("❌ Key not found!")
        return
    
    devices_str, used_count = result
    devices = json.loads(devices_str) if devices_str else []
    
    if device_to_remove in devices:
        devices.remove(device_to_remove)
        new_used_count = len(devices)
        cursor.execute("UPDATE keys SET devices = ?, used_count = ? WHERE key = ?",
                       (json.dumps(devices), new_used_count, key))
        conn.commit()
        await update.message.reply_text(f"✅ Device `{device_to_remove[:20]}...` removed from key `{key}`")
    else:
        await update.message.reply_text("❌ Device not found in this key!")

# ========== DELETE KEY COMMAND ==========
async def delete_command(update, context):
    """Delete a key permanently from database"""
    if len(context.args) != 1:
        await update.message.reply_text("❌ Usage: /delete KEY")
        return
    
    key = context.args[0]
    
    # Check if key exists
    cursor.execute("SELECT key, status FROM keys WHERE key = ?", (key,))
    result = cursor.fetchone()
    
    if not result:
        await update.message.reply_text("❌ Key not found!")
        return
    
    key_val, status = result
    
    # Delete the key
    cursor.execute("DELETE FROM keys WHERE key = ?", (key,))
    conn.commit()
    
    await update.message.reply_text(f"""
✅ **KEY DELETED PERMANENTLY!**

🔑 **Key:** `{key_val}`
📊 **Previous Status:** {status}

⚠️ This key can no longer be used by anyone!
    """)

# ========== MAIN ==========
def main():
    print("=" * 50)
    print("🔥 SHADOW KEY BOT v5.0 - TIME REMAINING 🔥")
    print("=" * 50)
    
    # Start Flask API
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    print(f"✅ API Server running on port {NGROK_PORT}")
    
    # Get ngrok URL
    ngrok_url = get_ngrok_url()
    if ngrok_url:
        print(f"✅ Ngrok detected: {ngrok_url}")
    else:
        print("⚠️ Make sure ngrok is running: ngrok http 5000")
    
    # Start Telegram Bot
    app = Application.builder().token(BOT_TOKEN).build()
    
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("genkey", genkey_command))
    app.add_handler(CommandHandler("keys", keys_command))
    app.add_handler(CommandHandler("link", link_command))
    app.add_handler(CommandHandler("info", info_command))
    app.add_handler(CommandHandler("time", time_command))
    app.add_handler(CommandHandler("used", used_command))
    app.add_handler(CommandHandler("reset", reset_command))
    app.add_handler(CommandHandler("remove", remove_command))
    app.add_handler(CommandHandler("delete", delete_command))  # New delete command
    
    print(f"✅ Bot Started!")
    print(f"🌐 API URL: {ngrok_url}/verify")
    print("=" * 50)
    print("\n📱 **COMMANDS:**")
    print("/genkey 1D 10 - Generate key")
    print("/keys - List all keys")
    print("/info KEY - Full key details")
    print("/time KEY - Check remaining time")
    print("/used KEY - Quick status check")
    print("/reset KEY - Reset key devices")
    print("/remove KEY DEVICE - Remove device")
    print("/delete KEY - Delete key permanently")
    print("=" * 50)
    
    app.run_polling()

if __name__ == "__main__":
    main()