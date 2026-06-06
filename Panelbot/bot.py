import telebot
from telebot import types
import os
import sys
import re
import logging
from datetime import datetime, timedelta
from dotenv import load_dotenv
from database import db
from utils import is_owner, is_main_owner, is_reseller, is_authorized, format_stock_message, format_text

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Check required environment variables
BOT_TOKEN = os.getenv('BOT_TOKEN')
MAIN_OWNER_ID_str = os.getenv('MAIN_OWNER_ID')

if not BOT_TOKEN:
    print("❌ Error: BOT_TOKEN not found in .env file!")
    sys.exit(1)

if not MAIN_OWNER_ID_str:
    print("❌ Error: MAIN_OWNER_ID not found in .env file!")
    sys.exit(1)

try:
    MAIN_OWNER_ID = int(MAIN_OWNER_ID_str)
    print(f"✅ Main Owner ID loaded: {MAIN_OWNER_ID}")
except ValueError:
    print(f"❌ Error: MAIN_OWNER_ID must be a number, got '{MAIN_OWNER_ID_str}'")
    sys.exit(1)

bot = telebot.TeleBot(BOT_TOKEN)

# ============ APK DIRECTORY SETUP ============
APK_DIR = "apk_files"
if not os.path.exists(APK_DIR):
    os.makedirs(APK_DIR)
    print(f"✅ Created APK directory: {os.path.abspath(APK_DIR)}")
else:
    print(f"✅ APK directory exists: {os.path.abspath(APK_DIR)}")

# Store user states
user_states = {}

# ============ MAIN MENU KEYBOARD ============
def main_menu_keyboard(user_id):
    """Create main menu keyboard based on user role"""
    markup = types.ReplyKeyboardMarkup(row_width=2, resize_keyboard=True)
    
    # First check if user is owner (including main owner)
    if is_owner(user_id):
        print(f"✅ User {user_id} is OWNER - showing owner menu")
        btn1 = types.KeyboardButton("📦 STOCK")
        btn2 = types.KeyboardButton("➕ ADD STOCK")
        btn3 = types.KeyboardButton("👥 RESELLER MENU")
        btn4 = types.KeyboardButton("📊 STATS MENU")
        btn5 = types.KeyboardButton("🔑 BUY KEY")
        btn6 = types.KeyboardButton("📱 APK MENU")
        btn7 = types.KeyboardButton("🔍 CHECK KEY")
        btn8 = types.KeyboardButton("📋 HELP")
        markup.row(btn1, btn2)
        markup.row(btn3, btn4)
        markup.row(btn5, btn6)
        markup.row(btn7, btn8)
    elif is_reseller(user_id):
        print(f"✅ User {user_id} is RESELLER - showing reseller menu")
        btn1 = types.KeyboardButton("📦 STOCK")
        btn2 = types.KeyboardButton("💰 BALANCE")
        btn3 = types.KeyboardButton("🔑 SELL KEY")
        btn4 = types.KeyboardButton("📊 MY STATS")
        btn5 = types.KeyboardButton("📱 DOWNLOAD APK")
        btn6 = types.KeyboardButton("🔍 CHECK KEY")
        btn7 = types.KeyboardButton("📋 HELP")
        markup.row(btn1, btn2)
        markup.row(btn3, btn4)
        markup.row(btn5, btn6)
        markup.row(btn7)
    else:
        print(f"ℹ️ User {user_id} is NORMAL USER - showing user menu")
        btn1 = types.KeyboardButton("📱 DOWNLOAD APK")
        btn2 = types.KeyboardButton("🔍 CHECK KEY")
        btn3 = types.KeyboardButton("📋 HELP")
        markup.row(btn1, btn2)
        markup.row(btn3)
    
    return markup

# ============ RESELLER SUB MENU (Keyboard) ============
def reseller_sub_menu():
    """Reseller management sub menu as keyboard"""
    markup = types.ReplyKeyboardMarkup(row_width=2, resize_keyboard=True)
    btn_list = types.KeyboardButton("📋 LIST RESELLERS")
    btn_add = types.KeyboardButton("➕ ADD RESELLER")
    btn_remove = types.KeyboardButton("❌ REMOVE RESELLER")
    btn_balance = types.KeyboardButton("💰 ADD BALANCE")
    btn_stats = types.KeyboardButton("📊 RESELLER STATS")
    btn_back = types.KeyboardButton("◀️ BACK TO MAIN")
    markup.row(btn_list, btn_add)
    markup.row(btn_remove, btn_balance)
    markup.row(btn_stats, btn_back)
    return markup

# ============ STATS SUB MENU (Keyboard) ============
def stats_sub_menu():
    """Statistics sub menu as keyboard"""
    markup = types.ReplyKeyboardMarkup(row_width=2, resize_keyboard=True)
    btn_all = types.KeyboardButton("📊 ALL RESELLERS STATS")
    btn_sold = types.KeyboardButton("🔑 SOLD KEYS")
    btn_sold_summary = types.KeyboardButton("📈 SOLD SUMMARY")
    btn_sold_date = types.KeyboardButton("📅 SOLD BY DATE")
    btn_added = types.KeyboardButton("➕ ADDED KEYS")
    btn_back = types.KeyboardButton("◀️ BACK TO MAIN")
    markup.row(btn_all, btn_sold)
    markup.row(btn_sold_summary, btn_sold_date)
    markup.row(btn_added, btn_back)
    return markup

# ============ APK SUB MENU (Keyboard) ============
def apk_sub_menu():
    """APK management sub menu as keyboard"""
    markup = types.ReplyKeyboardMarkup(row_width=2, resize_keyboard=True)
    btn_upload = types.KeyboardButton("📤 UPLOAD APK")
    btn_list = types.KeyboardButton("📋 LIST APKS")
    btn_delete = types.KeyboardButton("🗑️ DELETE APK")
    btn_active = types.KeyboardButton("⭐ SET ACTIVE APK")
    btn_check = types.KeyboardButton("🔍 CHECK APK STATUS")
    btn_download = types.KeyboardButton("📱 DOWNLOAD APK")
    btn_back = types.KeyboardButton("◀️ BACK TO MAIN")
    markup.row(btn_upload, btn_list)
    markup.row(btn_delete, btn_active)
    markup.row(btn_check, btn_download)
    markup.row(btn_back)
    return markup

# ============ KEY TYPE KEYBOARD (Inline) ============
def key_type_keyboard(action="buy"):
    """Inline keyboard for selecting key type"""
    markup = types.InlineKeyboardMarkup(row_width=3)
    
    days = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 60]
    for day in days:
        btn = types.InlineKeyboardButton(f"{day} DAYS", callback_data=f"{action}_day_{day}")
        markup.add(btn)
    
    hours = [5, 12]
    for hour in hours:
        btn = types.InlineKeyboardButton(f"{hour} HOURS", callback_data=f"{action}_hour_{hour}")
        markup.add(btn)
    
    return markup

# ============ START COMMAND ============
@bot.message_handler(commands=['start'])
def start_command(message):
    user_id = message.from_user.id
    first_name = message.from_user.first_name
    
    print(f"📱 Start command from user: {user_id}, Name: {first_name}")
    
    markup = main_menu_keyboard(user_id)
    
    if is_owner(user_id):
        text = format_text(f"""
╔══════════════════════════════════════╗
║         🤖 WELCOME OWNER 🤖           ║
╚══════════════════════════════════════╝

👑 {first_name} 👑

🔥 BEST SERVER FREEZE DDoS APK
⚡ RESELLING PANEL BOT

✅ FREE keys for owners (No balance deduction)
✅ Use buttons below to navigate

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
""")
    elif is_reseller(user_id):
        reseller = db.get_reseller(user_id)
        if reseller:
            expiry_date = reseller.get('expiry_date')
            expiry_str = expiry_date.strftime('%Y-%m-%d') if expiry_date else "Not set"
            text = format_text(f"""
╔══════════════════════════════════════╗
║        📦 WELCOME RESELLER 📦         ║
╚══════════════════════════════════════╝

🔥 {first_name} 🔥

💰 BALANCE: ₹{reseller.get('balance', 0)}
📅 EXPIRY: {expiry_str}
🔑 KEYS SOLD: {reseller.get('total_keys_sold', 0)}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
""")
        else:
            text = format_text(f"✅ Welcome Reseller {first_name}!\nUse buttons below.")
    else:
        text = format_text(f"""
╔══════════════════════════════════════╗
║         🎮 WELCOME USER 🎮            ║
╚══════════════════════════════════════╝

🔥 {first_name} 🔥

⚡ BEST SERVER FREEZE DDoS APK
💀 RESELLING PANEL BOT

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
""")
    
    bot.reply_to(message, text, reply_markup=markup)

# ============ BUTTON HANDLERS ============
@bot.message_handler(func=lambda message: message.text == "📦 STOCK")
def stock_button(message):
    stock_command(message)

@bot.message_handler(func=lambda message: message.text == "➕ ADD STOCK")
def add_stock_button(message):
    if is_owner(message.from_user.id):
        bot.reply_to(message, format_text("""
📝 Send key in format:
/addstock KEY123 day 7 350

Example: /addstock KEY123 day 7 350

Valid days: 1,2,3,4,5,6,7,8,9,10,15,20,30,60
Valid hours: 5,12
"""))
    else:
        bot.reply_to(message, format_text("❌ Only owners can add stock!"))

# Reseller Menu Buttons
@bot.message_handler(func=lambda message: message.text == "👥 RESELLER MENU")
def reseller_menu_button(message):
    if is_owner(message.from_user.id):
        markup = reseller_sub_menu()
        bot.reply_to(message, format_text("📋 RESELLER MANAGEMENT MENU"), reply_markup=markup)
    else:
        bot.reply_to(message, format_text("❌ Only owners can access reseller menu!"))

@bot.message_handler(func=lambda message: message.text == "📋 LIST RESELLERS")
def list_resellers_button(message):
    if is_owner(message.from_user.id):
        resellers_list_command(message)
    else:
        bot.reply_to(message, format_text("❌ Only owners can view resellers!"))

@bot.message_handler(func=lambda message: message.text == "➕ ADD RESELLER")
def add_reseller_button(message):
    if is_owner(message.from_user.id):
        bot.reply_to(message, format_text("📝 Usage: /addreseller <user_id> <balance> <days>\nExample: /addreseller 123456789 1000 30"))
    else:
        bot.reply_to(message, format_text("❌ Only owners can add resellers!"))

@bot.message_handler(func=lambda message: message.text == "❌ REMOVE RESELLER")
def remove_reseller_button(message):
    if is_owner(message.from_user.id):
        bot.reply_to(message, format_text("📝 Usage: /removereseller <user_id>\nExample: /removereseller 123456789"))
    else:
        bot.reply_to(message, format_text("❌ Only owners can remove resellers!"))

@bot.message_handler(func=lambda message: message.text == "💰 ADD BALANCE")
def add_balance_button(message):
    if is_owner(message.from_user.id):
        bot.reply_to(message, format_text("📝 Usage: /addbalance <user_id> <amount>\nExample: /addbalance 123456789 500"))
    else:
        bot.reply_to(message, format_text("❌ Only owners can add balance!"))

@bot.message_handler(func=lambda message: message.text == "📊 RESELLER STATS")
def reseller_stats_button(message):
    if is_owner(message.from_user.id):
        bot.reply_to(message, format_text("📝 Usage: /resellerstats <user_id>\nExample: /resellerstats 123456789"))
    else:
        bot.reply_to(message, format_text("❌ Only owners can view reseller stats!"))

# Stats Menu Buttons
@bot.message_handler(func=lambda message: message.text == "📊 STATS MENU")
def stats_menu_button(message):
    if is_owner(message.from_user.id):
        markup = stats_sub_menu()
        bot.reply_to(message, format_text("📊 STATISTICS MENU"), reply_markup=markup)
    else:
        bot.reply_to(message, format_text("❌ Only owners can access stats menu!"))

@bot.message_handler(func=lambda message: message.text == "📊 ALL RESELLERS STATS")
def all_stats_button(message):
    if is_owner(message.from_user.id):
        all_stats_command(message)
    else:
        bot.reply_to(message, format_text("❌ Only owners can view all stats!"))

@bot.message_handler(func=lambda message: message.text == "🔑 SOLD KEYS")
def sold_keys_button(message):
    if is_owner(message.from_user.id):
        sold_keys_command(message)
    else:
        bot.reply_to(message, format_text("❌ Only owners can view sold keys!"))

@bot.message_handler(func=lambda message: message.text == "📈 SOLD SUMMARY")
def sold_summary_button(message):
    if is_owner(message.from_user.id):
        sold_summary_command(message)
    else:
        bot.reply_to(message, format_text("❌ Only owners can view sold summary!"))

@bot.message_handler(func=lambda message: message.text == "📅 SOLD BY DATE")
def sold_date_button(message):
    if is_owner(message.from_user.id):
        bot.reply_to(message, format_text("📝 Usage: /soldbydate <days>\nExample: /soldbydate 7"))
    else:
        bot.reply_to(message, format_text("❌ Only owners can view sold by date!"))

@bot.message_handler(func=lambda message: message.text == "➕ ADDED KEYS")
def added_keys_button(message):
    if is_owner(message.from_user.id):
        added_keys_command(message)
    else:
        bot.reply_to(message, format_text("❌ Only owners can view added keys!"))

# APK Menu Buttons
@bot.message_handler(func=lambda message: message.text == "📱 APK MENU")
def apk_menu_button(message):
    if is_owner(message.from_user.id):
        markup = apk_sub_menu()
        bot.reply_to(message, format_text("📱 APK MANAGEMENT MENU"), reply_markup=markup)
    else:
        bot.reply_to(message, format_text("❌ Only owners can access APK menu!"))

@bot.message_handler(func=lambda message: message.text == "📤 UPLOAD APK")
def upload_apk_button(message):
    if is_main_owner(message.from_user.id):
        uploadapk_command(message)
    else:
        bot.reply_to(message, format_text("❌ Only Master Owner can upload APK!"))

@bot.message_handler(func=lambda message: message.text == "📋 LIST APKS")
def list_apks_button(message):
    if is_main_owner(message.from_user.id):
        apklist_command(message)
    else:
        bot.reply_to(message, format_text("❌ Only Master Owner can list APKs!"))

@bot.message_handler(func=lambda message: message.text == "🗑️ DELETE APK")
def delete_apk_button(message):
    if is_main_owner(message.from_user.id):
        bot.reply_to(message, format_text("📝 Usage: /deleteapk <filename>\nExample: /deleteapk app_v1.0.apk"))
    else:
        bot.reply_to(message, format_text("❌ Only Master Owner can delete APK!"))

@bot.message_handler(func=lambda message: message.text == "⭐ SET ACTIVE APK")
def set_active_apk_button(message):
    if is_main_owner(message.from_user.id):
        bot.reply_to(message, format_text("📝 Usage: /setactiveapk <filename>\nExample: /setactiveapk app_v1.0.apk"))
    else:
        bot.reply_to(message, format_text("❌ Only Master Owner can set active APK!"))

@bot.message_handler(func=lambda message: message.text == "🔍 CHECK APK STATUS")
def check_apk_status_button(message):
    if is_main_owner(message.from_user.id):
        checkapk_command(message)
    else:
        bot.reply_to(message, format_text("❌ Only Master Owner can check APK status!"))

@bot.message_handler(func=lambda message: message.text == "📱 DOWNLOAD APK")
def download_apk_button(message):
    apk_command(message)

# Back to Main Menu
@bot.message_handler(func=lambda message: message.text == "◀️ BACK TO MAIN")
def back_to_main_menu(message):
    markup = main_menu_keyboard(message.from_user.id)
    bot.reply_to(message, format_text("🏠 Main Menu"), reply_markup=markup)

@bot.message_handler(func=lambda message: message.text == "📊 MY STATS")
def my_stats_button(message):
    if is_reseller(message.from_user.id):
        my_stats_command(message)
    else:
        bot.reply_to(message, format_text("❌ Only resellers can view their stats!"))

@bot.message_handler(func=lambda message: message.text == "🔑 BUY KEY")
def buy_key_button(message):
    if is_owner(message.from_user.id):
        markup = key_type_keyboard("buy")
        bot.reply_to(message, format_text("📱 Select key type to buy (FREE for owners):"), reply_markup=markup)
    else:
        bot.reply_to(message, format_text("❌ Only owners can buy keys!"))

@bot.message_handler(func=lambda message: message.text == "🔑 SELL KEY")
def sell_key_button(message):
    if is_reseller(message.from_user.id):
        markup = key_type_keyboard("sell")
        bot.reply_to(message, format_text("📱 Select key type to sell:"), reply_markup=markup)
    else:
        bot.reply_to(message, format_text("❌ Only resellers can sell keys!"))

@bot.message_handler(func=lambda message: message.text == "💰 BALANCE")
def balance_button(message):
    if is_reseller(message.from_user.id):
        balance_command(message)
    else:
        bot.reply_to(message, format_text("❌ Only resellers can check balance!"))

@bot.message_handler(func=lambda message: message.text == "📱 APK")
def apk_button(message):
    apk_command(message)

@bot.message_handler(func=lambda message: message.text == "🔍 CHECK KEY")
def check_key_button(message):
    bot.reply_to(message, format_text("📝 Send key to check:\n/checkkey KEY123"))

@bot.message_handler(func=lambda message: message.text == "📋 HELP")
def help_button(message):
    help_command(message)

# ============ CALLBACK QUERY HANDLERS ============
@bot.callback_query_handler(func=lambda call: call.data.startswith('buy_'))
def handle_buy_callback(call):
    if not is_owner(call.from_user.id):
        bot.answer_callback_query(call.id, "❌ Only owners can buy keys!", show_alert=True)
        return
    
    try:
        parts = call.data.split('_')
        key_type = parts[1]
        key_value = int(parts[2])
        
        stock_count = db.get_stock_count(key_type, key_value)
        if stock_count == 0:
            bot.answer_callback_query(call.id, f"❌ Out of stock! No {key_value} {key_type}(s) available!", show_alert=True)
            return
        
        key_data = db.get_key_from_stock(key_type, key_value)
        if not key_data:
            bot.answer_callback_query(call.id, "❌ Error getting key!", show_alert=True)
            return
        
        # OWNERS GET FREE KEYS - No balance check
        success, result = db.sell_key(key_data['key'], call.from_user.id, call.from_user.id)
        
        if success:
            bot.answer_callback_query(call.id, f"✅ FREE Key purchased successfully!", show_alert=True)
            bot.send_message(call.from_user.id, format_text(f"""
🎉 FREE KEY PURCHASED! 🎉

🔑 Key: {key_data['key']}
📅 Validity: {key_value} {key_type}(s)
💰 Price: FREE for Owner!

Thank you!
"""))
        else:
            bot.answer_callback_query(call.id, f"❌ {result}", show_alert=True)
            
    except Exception as e:
        bot.answer_callback_query(call.id, f"❌ Error: {str(e)}", show_alert=True)

@bot.callback_query_handler(func=lambda call: call.data.startswith('sell_'))
def handle_sell_callback(call):
    if not is_reseller(call.from_user.id):
        bot.answer_callback_query(call.id, "❌ Only resellers can sell keys!", show_alert=True)
        return
    
    try:
        parts = call.data.split('_')
        key_type = parts[1]
        key_value = int(parts[2])
        
        stock_count = db.get_stock_count(key_type, key_value)
        if stock_count == 0:
            bot.answer_callback_query(call.id, f"❌ Out of stock! No {key_value} {key_type}(s) available!", show_alert=True)
            return
        
        key_data = db.get_key_from_stock(key_type, key_value)
        if not key_data:
            bot.answer_callback_query(call.id, "❌ Error getting key!", show_alert=True)
            return
        
        # RESELLERS MUST HAVE BALANCE
        reseller = db.get_reseller(call.from_user.id)
        if reseller.get('balance', 0) < key_data['price']:
            bot.answer_callback_query(call.id, f"❌ Insufficient balance!\nYour balance: ₹{reseller.get('balance', 0)}\nKey price: ₹{key_data['price']}", show_alert=True)
            return
        
        success, result = db.sell_key(key_data['key'], call.from_user.id, call.from_user.id)
        
        if success:
            new_balance = reseller.get('balance', 0) - key_data['price']
            bot.answer_callback_query(call.id, f"✅ Key purchased successfully!", show_alert=True)
            bot.send_message(call.from_user.id, format_text(f"""
🎉 KEY PURCHASED SUCCESSFULLY! 🎉

🔑 Key: {key_data['key']}
📅 Validity: {key_value} {key_type}(s)
💰 Price: ₹{key_data['price']}

💵 Remaining balance: ₹{new_balance}

Thank you!
"""))
        else:
            bot.answer_callback_query(call.id, f"❌ {result}", show_alert=True)
            
    except Exception as e:
        bot.answer_callback_query(call.id, f"❌ Error: {str(e)}", show_alert=True)

# ============ APK COMMANDS ============
@bot.message_handler(commands=['apk'])
def apk_command(message):
    try:
        active_apk = db.get_active_apk()
        
        if not active_apk:
            bot.reply_to(message, format_text("""
╔══════════════════════════════════════╗
║         📱 NO APK AVAILABLE          ║
╚══════════════════════════════════════╝

❌ No APK file is currently available.
Please contact administrator.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
⚠️ Powered by CYBER KING
"""))
            return
        
        file_path = os.path.join(APK_DIR, active_apk['file_name'])
        
        if not os.path.exists(file_path):
            bot.reply_to(message, format_text(f"❌ APK file not found!\n{active_apk['file_name']}"))
            return
        
        bot.send_chat_action(message.chat.id, 'upload_document')
        
        with open(file_path, 'rb') as f:
            bot.send_document(message.chat.id, f, caption=format_text(f"""
📱━━━━━━━━━━━━━━━━━━━━━━━📱
     DOWNLOAD APK
📱━━━━━━━━━━━━━━━━━━━━━━━📱

📱 FILE: {active_apk['file_name']}
📦 SIZE: {active_apk.get('size_mb', 0)} MB

✅ Click to download!
━━━━━━━━━━━━━━━━━━━━━━━
⚠️ Powered by CYBER KING
"""))
        
        db.log_apk_download(
            user_id=message.from_user.id,
            username=message.from_user.username or str(message.from_user.id),
            apk_id=active_apk['_id'],
            apk_name=active_apk['file_name']
        )
        
    except Exception as e:
        logger.error(f"Apk error: {e}")
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['uploadapk'])
def uploadapk_command(message):
    if not is_main_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Master Owner only!"))
        return
    
    try:
        user_states[message.chat.id] = 'waiting_apk'
        bot.reply_to(message, format_text("""
📱━━━━━━━━━━━━━━━━━━━━━━━📱
     APK UPLOAD
📱━━━━━━━━━━━━━━━━━━━━━━━📱

📝 Send me the APK file to upload.

✅ Requirements:
├─• .apk format
├─• Max 50MB
└─• Master Owner only

💡 Send /cancel to cancel
━━━━━━━━━━━━━━━━━━━━━━━
⚠️ Powered by CYBER KING
"""))
    except Exception as e:
        bot.reply_to(message, f"❌ Error: {str(e)}")

@bot.message_handler(content_types=['document'])
def handle_apk_upload(message):
    chat_id = message.chat.id
    
    if chat_id not in user_states or user_states[chat_id] != 'waiting_apk':
        return
    
    if not is_main_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Master Owner only!"))
        if chat_id in user_states:
            del user_states[chat_id]
        return
    
    try:
        document = message.document
        file_name = document.file_name
        
        if not file_name.lower().endswith('.apk'):
            bot.reply_to(message, format_text("❌ Invalid format! Send .apk file only."))
            if chat_id in user_states:
                del user_states[chat_id]
            return
        
        if document.file_size > 50 * 1024 * 1024:
            bot.reply_to(message, format_text(f"❌ File too large! Max 50MB. Yours: {document.file_size / (1024 * 1024):.2f} MB"))
            if chat_id in user_states:
                del user_states[chat_id]
            return
        
        processing_msg = bot.reply_to(message, format_text(f"🔄 Uploading {file_name}..."))
        
        file_info = bot.get_file(document.file_id)
        downloaded_file = bot.download_file(file_info.file_path)
        
        save_path = os.path.join(APK_DIR, file_name)
        with open(save_path, 'wb') as f:
            f.write(downloaded_file)
        
        file_size = os.path.getsize(save_path)
        size_mb = file_size / (1024 * 1024)
        
        from database import get_current_time
        current_time = get_current_time()
        
        existing = db.apk_files.find_one({"file_name": file_name})
        if existing:
            db.apk_files.update_one(
                {"file_name": file_name},
                {"$set": {
                    "file_id": document.file_id,
                    "file_size": file_size,
                    "size_mb": round(size_mb, 2),
                    "uploaded_by": message.from_user.id,
                    "uploaded_by_name": message.from_user.username or str(message.from_user.id),
                    "uploaded_at": current_time,
                    "updated": True
                }}
            )
        else:
            db.apk_files.insert_one({
                "file_name": file_name,
                "file_id": document.file_id,
                "file_size": file_size,
                "size_mb": round(size_mb, 2),
                "uploaded_by": message.from_user.id,
                "uploaded_by_name": message.from_user.username or str(message.from_user.id),
                "uploaded_at": current_time,
                "is_active": False
            })
        
        apk_count = db.apk_files.count_documents({})
        if apk_count == 1:
            db.apk_files.update_many({}, {"$set": {"is_active": False}})
            db.apk_files.update_one({"file_name": file_name}, {"$set": {"is_active": True}})
        
        bot.edit_message_text(
            format_text(f"✅ APK Uploaded!\n📱 {file_name}\n📦 {size_mb:.2f} MB"),
            chat_id=processing_msg.chat.id,
            message_id=processing_msg.message_id
        )
        
        if chat_id in user_states:
            del user_states[chat_id]
        
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))
        if chat_id in user_states:
            del user_states[chat_id]

@bot.message_handler(commands=['cancel'])
def cancel_upload(message):
    chat_id = message.chat.id
    if chat_id in user_states:
        del user_states[chat_id]
        bot.reply_to(message, format_text("❌ Upload cancelled."))

@bot.message_handler(commands=['apklist'])
def apklist_command(message):
    if not is_main_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Master Owner only command!"))
        return
    
    try:
        apks = list(db.apk_files.find().sort("uploaded_at", -1))
        
        if not apks:
            bot.reply_to(message, format_text("📭 No APK files found."))
            return
        
        text = format_text("📱 APK FILES LIST 📱\n\n")
        for idx, apk in enumerate(apks, 1):
            status = "✅ ACTIVE" if apk.get('is_active') else "❌"
            text += f"{idx}. {status} {apk['file_name']} - {apk.get('size_mb', 0)} MB\n"
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['deleteapk'])
def deleteapk_command(message):
    if not is_main_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Master Owner only!"))
        return
    
    try:
        args = message.text.split()
        if len(args) < 2:
            bot.reply_to(message, format_text("Usage: /deleteapk <filename>"))
            return
        
        file_name = ' '.join(args[1:])
        apk_data = db.apk_files.find_one({"file_name": file_name})
        
        if not apk_data:
            bot.reply_to(message, format_text(f"❌ APK '{file_name}' not found!"))
            return
        
        file_path = os.path.join(APK_DIR, file_name)
        if os.path.exists(file_path):
            os.remove(file_path)
        
        db.apk_files.delete_one({"_id": apk_data['_id']})
        
        bot.reply_to(message, format_text(f"✅ APK '{file_name}' deleted successfully!"))
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['setactiveapk'])
def setactiveapk_command(message):
    if not is_main_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Master Owner only!"))
        return
    
    try:
        args = message.text.split()
        if len(args) < 2:
            bot.reply_to(message, format_text("Usage: /setactiveapk <filename>"))
            return
        
        file_name = ' '.join(args[1:])
        apk_data = db.apk_files.find_one({"file_name": file_name})
        
        if not apk_data:
            bot.reply_to(message, format_text(f"❌ APK '{file_name}' not found!"))
            return
        
        db.apk_files.update_many({}, {"$set": {"is_active": False}})
        db.apk_files.update_one({"_id": apk_data['_id']}, {"$set": {"is_active": True}})
        
        bot.reply_to(message, format_text(f"✅ '{file_name}' is now the active APK!"))
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['checkapk'])
def checkapk_command(message):
    if not is_main_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Master Owner only!"))
        return
    
    try:
        apks = list(db.apk_files.find())
        files_in_dir = os.listdir(APK_DIR) if os.path.exists(APK_DIR) else []
        
        text = format_text(f"""
📊 APK STATUS REPORT
━━━━━━━━━━━━━━━━━━━
📦 Database: {len(apks)} files
📁 Files on disk: {len(files_in_dir)} files
""")
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

# ============ HELP COMMAND ============
@bot.message_handler(commands=['help'])
def help_command(message):
    user_id = message.from_user.id
    markup = main_menu_keyboard(user_id)
    
    if is_owner(user_id):
        help_text = format_text("""
╔══════════════════════════════════════╗
║         👑 OWNER COMMANDS 👑          ║
╚══════════════════════════════════════╝

🔹 Use the buttons below to access all features:
• 📦 STOCK - View available keys
• ➕ ADD STOCK - Add new keys
• 👥 RESELLER MENU - Manage resellers
• 📊 STATS MENU - View statistics
• 🔑 BUY KEY - Get FREE keys
• 📱 APK MENU - Manage APK files
• 🔍 CHECK KEY - Verify a key
• 📋 HELP - Show this menu

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
""")
    elif is_reseller(user_id):
        help_text = format_text("""
╔══════════════════════════════════════╗
║         📦 RESELLER COMMANDS 📦       ║
╚══════════════════════════════════════╝

🔹 Use the buttons below:
• 📦 STOCK - View available keys
• 💰 BALANCE - Check your balance
• 🔑 SELL KEY - Buy keys (deducts from balance)
• 📊 MY STATS - View your sales stats
• 📱 DOWNLOAD APK - Download APK
• 🔍 CHECK KEY - Verify a key
• 📋 HELP - Show this menu

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
""")
    else:
        help_text = format_text("""
╔══════════════════════════════════════╗
║         🎮 USER COMMANDS 🎮           ║
╚══════════════════════════════════════╝

🔹 Use the buttons below:
• 📱 DOWNLOAD APK - Download APK
• 🔍 CHECK KEY - Verify a key
• 📋 HELP - Show this menu

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
""")
    
    bot.reply_to(message, help_text, reply_markup=markup)

# ============ REST OF THE COMMANDS ============
@bot.message_handler(commands=['stock'])
def stock_command(message):
    if not is_authorized(message.from_user.id):
        bot.reply_to(message, format_text("❌ Not authorized!"))
        return
    
    stock = db.get_all_stock()
    if not stock:
        bot.reply_to(message, format_text("📦 No keys in stock!"))
    else:
        text = format_stock_message(stock)
        bot.reply_to(message, format_text(text))

@bot.message_handler(commands=['addstock'])
def add_stock_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can add stock!"))
        return
    
    try:
        args = message.text.split()
        if len(args) < 5:
            bot.reply_to(message, format_text("Usage: /addstock <key> <type> <value> <price>\nExample: /addstock KEY123 day 7 350"))
            return
        
        key = args[1]
        validity_type = args[2].lower()
        validity_value = int(args[3])
        price = int(args[4])
        
        success, result = db.add_key_to_stock(key, validity_type, validity_value, price, message.from_user.id)
        
        if success:
            bot.reply_to(message, format_text(f"✅ Key added!\nKey: {key}\nValidity: {validity_value} {validity_type}(s)\nPrice: ₹{price}"))
        else:
            bot.reply_to(message, format_text(f"❌ {result}"))
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['removestock'])
def remove_stock_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can remove stock!"))
        return
    
    try:
        args = message.text.split()
        if len(args) < 2:
            bot.reply_to(message, format_text("Usage: /removestock <key>\nExample: /removestock KEY123"))
            return
        
        key = args[1]
        if db.remove_key_from_stock(key):
            bot.reply_to(message, format_text(f"✅ Key {key} removed!"))
        else:
            bot.reply_to(message, format_text("❌ Key not found!"))
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['buy'])
def buy_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can use /buy command!"))
        return
    
    markup = key_type_keyboard("buy")
    bot.reply_to(message, format_text("📱 Select key type to buy (FREE for owners):"), reply_markup=markup)

@bot.message_handler(commands=['sell'])
def sell_command(message):
    if not is_reseller(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only resellers can use /sell command!"))
        return
    
    markup = key_type_keyboard("sell")
    bot.reply_to(message, format_text("📱 Select key type to sell:"), reply_markup=markup)

@bot.message_handler(commands=['balance'])
def balance_command(message):
    if not is_reseller(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only resellers can check balance!"))
        return
    
    try:
        reseller = db.get_reseller(message.from_user.id)
        if not reseller:
            bot.reply_to(message, format_text("❌ Reseller not found!"))
            return
        
        text = format_text(f"""
💰 YOUR BALANCE 💰

Current Balance: ₹{reseller.get('balance', 0)}
Total Keys Purchased: {reseller.get('total_keys_sold', 0)}
Total Spent: ₹{reseller.get('total_revenue', 0)}
""")
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['mystats'])
def my_stats_command(message):
    if not is_reseller(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only resellers can view their stats!"))
        return
    
    try:
        stats = db.get_reseller_stats(message.from_user.id)
        if not stats:
            bot.reply_to(message, format_text("📊 No sales yet!"))
            return
        
        text = format_text(f"""
📊 YOUR STATISTICS 📊

💰 Balance: ₹{stats.get('balance', 0)}
🔑 Total Keys: {stats.get('total_keys_sold', 0)}
💵 Total Spent: ₹{stats.get('total_revenue', 0)}

BREAKDOWN:
""")
        for key, count in stats.get('stats', {}).items():
            if count > 0:
                text += f"• {key}: {count} keys\n"
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['stockinfo'])
def stock_info_command(message):
    if not is_reseller(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only resellers can check stock info!"))
        return
    
    valid_days = [1,2,3,4,5,6,7,8,9,10,15,20,30,60]
    valid_hours = [5,12]
    
    text = format_text("📦 AVAILABLE KEY TYPES 📦\n\nDAYS:\n")
    for days in valid_days:
        stock_count = db.get_stock_count('day', days)
        price = db.get_key_price('day', days)
        status = "✅" if stock_count > 0 else "❌"
        text += f"• {days} days: {status} ₹{price if price else 'N/A'} (Stock: {stock_count})\n"
    
    text += "\nHOURS:\n"
    for hours in valid_hours:
        stock_count = db.get_stock_count('hour', hours)
        price = db.get_key_price('hour', hours)
        status = "✅" if stock_count > 0 else "❌"
        text += f"• {hours} hours: {status} ₹{price if price else 'N/A'} (Stock: {stock_count})\n"
    
    bot.reply_to(message, text)

@bot.message_handler(commands=['addowner'])
def add_owner_command(message):
    if not is_main_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only main owner can add owners!"))
        return
    
    try:
        args = message.text.split()
        if len(args) < 2:
            bot.reply_to(message, format_text("Usage: /addowner <user_id>"))
            return
        
        user_id = int(args[1])
        username = args[2] if len(args) > 2 else None
        
        if db.add_owner(user_id, username):
            bot.reply_to(message, format_text(f"✅ New owner added: {user_id}"))
        else:
            bot.reply_to(message, format_text("❌ User is already an owner!"))
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['removeowner'])
def remove_owner_command(message):
    if not is_main_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only main owner can remove owners!"))
        return
    
    try:
        args = message.text.split()
        if len(args) < 2:
            bot.reply_to(message, format_text("Usage: /removeowner <user_id>"))
            return
        
        user_id = int(args[1])
        if user_id == MAIN_OWNER_ID:
            bot.reply_to(message, format_text("❌ Cannot remove main owner!"))
            return
        
        if db.remove_owner(user_id):
            bot.reply_to(message, format_text(f"✅ Owner {user_id} removed!"))
        else:
            bot.reply_to(message, format_text("❌ User is not an owner!"))
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['owners'])
def list_owners_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Not authorized!"))
        return
    
    owners = db.get_all_owners()
    text = format_text("👑 OWNERS LIST 👑\n\n")
    text += f"• Main Owner: {MAIN_OWNER_ID}\n"
    for owner in owners:
        text += f"• Owner: {owner['user_id']}"
        if owner.get('username'):
            text += f" (@{owner['username']})"
        text += "\n"
    bot.reply_to(message, text)

@bot.message_handler(commands=['addreseller'])
def add_reseller_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can add resellers!"))
        return
    
    try:
        args = message.text.split()
        if len(args) < 4:
            bot.reply_to(message, format_text("Usage: /addreseller <user_id> <balance> <days>"))
            return
        
        user_id = int(args[1])
        balance = int(args[2])
        expiry_days = int(args[3])
        
        db.add_reseller(user_id, None, balance, expiry_days)
        bot.reply_to(message, format_text(f"✅ Reseller added!\nUser ID: {user_id}\nBalance: ₹{balance}\nExpiry: {expiry_days} days"))
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['removereseller'])
def remove_reseller_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can remove resellers!"))
        return
    
    try:
        args = message.text.split()
        if len(args) < 2:
            bot.reply_to(message, format_text("Usage: /removereseller <user_id>"))
            return
        
        user_id = int(args[1])
        if db.remove_reseller(user_id):
            bot.reply_to(message, format_text(f"✅ Reseller {user_id} removed!"))
        else:
            bot.reply_to(message, format_text("❌ Reseller not found!"))
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['addbalance'])
def add_balance_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can add balance!"))
        return
    
    try:
        args = message.text.split()
        if len(args) < 3:
            bot.reply_to(message, format_text("Usage: /addbalance <user_id> <amount>"))
            return
        
        user_id = int(args[1])
        amount = int(args[2])
        
        reseller = db.get_reseller(user_id)
        if reseller:
            current_balance = reseller.get('balance', 0)
            new_balance = current_balance + amount
            db.update_reseller_balance(user_id, new_balance)
            bot.reply_to(message, format_text(f"✅ Added ₹{amount}\nReseller: {user_id}\nNew balance: ₹{new_balance}"))
        else:
            bot.reply_to(message, format_text("❌ Reseller not found!"))
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['resellers'])
def resellers_list_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can view resellers!"))
        return
    
    try:
        resellers = db.get_all_resellers()
        if not resellers:
            bot.reply_to(message, format_text("📦 No resellers found."))
            return
        
        text = format_text("📦 RESELLERS LIST 📦\n\n")
        for reseller in resellers:
            text += f"👤 ID: {reseller.get('user_id')}\n"
            if reseller.get('username'):
                text += f"📛 @{reseller.get('username')}\n"
            text += f"💰 Balance: ₹{reseller.get('balance', 0)}\n"
            text += f"🔑 Sold: {reseller.get('total_keys_sold', 0)}\n"
            text += "─" * 20 + "\n"
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['resellerstats'])
def reseller_stats_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can view reseller stats!"))
        return
    
    try:
        args = message.text.split()
        if len(args) < 2:
            bot.reply_to(message, format_text("Usage: /resellerstats <user_id>"))
            return
        
        user_id = int(args[1])
        stats = db.get_reseller_stats(user_id)
        
        if not stats:
            bot.reply_to(message, format_text(f"No data for reseller {user_id}"))
            return
        
        text = format_text(f"📊 RESELLER STATS 📊\n\n👤 ID: {user_id}\n💰 Balance: ₹{stats.get('balance', 0)}\n🔑 Purchased: {stats.get('total_keys_sold', 0)}\n💵 Spent: ₹{stats.get('total_revenue', 0)}\n")
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['allstats'])
def all_stats_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can view all stats!"))
        return
    
    try:
        all_stats = db.get_all_resellers_stats()
        if not all_stats:
            bot.reply_to(message, format_text("No stats available."))
            return
        
        text = format_text("📊 ALL RESELLERS STATS 📊\n\n")
        for user_id, data in all_stats.items():
            username = data.get('username', str(user_id))
            text += f"👤 {username}\n💰 ₹{data.get('balance', 0)}\n🔑 {data.get('total_keys_sold', 0)} keys\n─\n"
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['soldkeys'])
def sold_keys_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can view sold keys!"))
        return
    
    try:
        sold_keys = db.get_all_sold_keys(limit=20)
        if not sold_keys:
            bot.reply_to(message, format_text("No sold keys found."))
            return
        
        text = format_text("🔑 RECENTLY SOLD KEYS 🔑\n\n")
        for key in sold_keys:
            sold_at = key.get('sold_at')
            date_str = sold_at.strftime('%Y-%m-%d %H:%M') if sold_at else "Unknown"
            text += f"• {key.get('key')}\n  {key.get('validity_value')}{key.get('validity_type')} - ₹{key.get('price')}\n  {date_str}\n\n"
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['soldsummary'])
def sold_summary_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can view sold keys summary!"))
        return
    
    try:
        summary = db.get_sold_keys_summary()
        text = format_text(f"📊 SOLD KEYS SUMMARY 📊\n\n🔑 Total: {summary['total_sold']}\n💰 Revenue: ₹{summary['total_revenue']}")
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['soldbydate'])
def sold_by_date_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can view sold keys by date!"))
        return
    
    try:
        args = message.text.split()
        days = int(args[1]) if len(args) > 1 else 7
        
        sold_keys = db.get_sold_keys_by_date(days)
        if not sold_keys:
            bot.reply_to(message, format_text(f"No keys sold in last {days} days."))
            return
        
        text = format_text(f"📊 KEYS SOLD IN LAST {days} DAYS 📊\n\nTotal: {len(sold_keys)} keys")
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['addedkeys'])
def added_keys_command(message):
    if not is_owner(message.from_user.id):
        bot.reply_to(message, format_text("❌ Only owners can view added keys!"))
        return
    
    try:
        all_keys = list(db.keys_stock.find({}, {'_id': 0}).sort('added_at', -1))
        if not all_keys:
            bot.reply_to(message, format_text("📦 No keys found."))
            return
        
        text = format_text("🔑 ALL KEYS WITH STATUS 🔑\n\n")
        sold_count = 0
        available_count = 0
        
        for key in all_keys:
            if key.get('sold', False):
                status = "🔴 SOLD"
                sold_count += 1
            else:
                status = "🟢 AVAILABLE"
                available_count += 1
            
            text += f"🔑 {key.get('key')}\n  {key.get('validity_value')}{key.get('validity_type')} - ₹{key.get('price', 0)}\n  {status}\n\n"
        
        text += f"📊 SUMMARY:\n🟢 Available: {available_count}\n🔴 Sold: {sold_count}\n📦 Total: {len(all_keys)}"
        bot.reply_to(message, text)
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

@bot.message_handler(commands=['checkkey'])
def check_key_command(message):
    try:
        args = message.text.split()
        if len(args) < 2:
            bot.reply_to(message, format_text("Usage: /checkkey <key>"))
            return
        
        key = args[1]
        key_data = db.check_key(key)
        
        if key_data:
            if key_data.get('sold', False):
                status = "🔴 Already sold"
            else:
                status = "🟢 Available"
            
            text = format_text(f"""
🔑 KEY INFO 🔑

Key: {key}
Status: {status}
Type: {key_data.get('validity_value', 0)} {key_data.get('validity_type', 'day')}(s)
Price: ₹{key_data.get('price', 0)}
""")
            bot.reply_to(message, text)
        else:
            bot.reply_to(message, format_text("❌ Invalid key!"))
    except Exception as e:
        bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))

# ============ IMPORT RESELLER HANDLERS ============
from reseller import register_reseller_handlers
register_reseller_handlers(bot)

# ============ ERROR HANDLER ============
@bot.message_handler(func=lambda message: True)
def echo_all(message):
    if message.text.startswith('/'):
        bot.reply_to(message, format_text("❌ Unknown command! Use /help or buttons"))

# ============ RUN BOT ============
if __name__ == "__main__":
    print("=" * 50)
    print("🤖 TELEGRAM SHOP BOT STARTING...")
    print("=" * 50)
    
    if not db.is_owner(MAIN_OWNER_ID):
        db.add_owner(MAIN_OWNER_ID, "Main Owner")
        print(f"✅ Main owner {MAIN_OWNER_ID} added to database!")
    else:
        print(f"✅ Main owner {MAIN_OWNER_ID} found in database")
    
    print(f"📊 Database: {os.getenv('DB_NAME', 'telegram_bot_db')}")
    print(f"👑 Main Owner ID: {MAIN_OWNER_ID}")
    print(f"📁 APK Directory: {os.path.abspath(APK_DIR)}")
    print(f"🔥 BEST SERVER FREEZE DDoS APK RESELLING PANEL BOT")
    
    try:
        bot_info = bot.get_me()
        print(f"🤖 Bot: @{bot_info.username}")
    except:
        print("🤖 Bot connected!")
    
    print("=" * 50)
    print("✅ Bot is running! Press Ctrl+C to stop")
    print("💀 POWERED BY CYBER KING")
    print("=" * 50)
    
    try:
        bot.infinity_polling()
    except KeyboardInterrupt:
        print("\n❌ Bot stopped")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")