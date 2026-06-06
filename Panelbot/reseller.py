import telebot
from telebot import types
from database import db
from datetime import datetime

# Import utils functions
from utils import is_owner, is_reseller, is_authorized, format_text

def register_reseller_handlers(bot):
    
    @bot.message_handler(commands=['addreseller'])
    def add_reseller_command(message):
        if not is_owner(message.from_user.id):
            bot.reply_to(message, format_text("❌ Only owners can add resellers!"))
            return
        
        try:
            args = message.text.split()
            if len(args) < 4:
                bot.reply_to(message, format_text("""
╔════════════════════════════════╗
║        📖 USAGE GUIDE          ║
╚════════════════════════════════╝

/addreseller <user_id> <balance> <expiry_days>

📝 EXAMPLE:
/addreseller 123456789 1000 30

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
                return
            
            user_id = int(args[1])
            balance = int(args[2])
            expiry_days = int(args[3])
            
            if balance < 0:
                bot.reply_to(message, format_text("❌ Balance cannot be negative!"))
                return
            
            if expiry_days <= 0:
                bot.reply_to(message, format_text("❌ Expiry days must be positive!"))
                return
            
            try:
                user = bot.get_chat(user_id)
                username = user.username
            except:
                username = None
            
            db.add_reseller(user_id, username, balance, expiry_days)
            bot.reply_to(message, format_text(f"""
╔════════════════════════════════╗
║       ✅ RESELLER ADDED ✅       ║
╚════════════════════════════════╝

👤 USER ID: {user_id}
📛 USERNAME: @{username if username else 'N/A'}
💰 BALANCE: ₹{balance}
📅 EXPIRY: {expiry_days} days

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
        except ValueError:
            bot.reply_to(message, format_text("❌ Invalid input! Please provide numbers only."))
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
                bot.reply_to(message, format_text("""
╔════════════════════════════════╗
║        📖 USAGE GUIDE          ║
╚════════════════════════════════╝

/removereseller <user_id>

📝 EXAMPLE:
/removereseller 123456789

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
                return
            
            user_id = int(args[1])
            if db.remove_reseller(user_id):
                bot.reply_to(message, format_text(f"""
╔════════════════════════════════╗
║     ✅ RESELLER REMOVED ✅       ║
╚════════════════════════════════╝

👤 USER ID: {user_id} removed successfully!

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
            else:
                bot.reply_to(message, format_text("❌ Reseller not found!"))
        except ValueError:
            bot.reply_to(message, format_text("❌ Invalid user_id! Please provide a number."))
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
                bot.reply_to(message, format_text("""
╔════════════════════════════════╗
║        📖 USAGE GUIDE          ║
╚════════════════════════════════╝

/addbalance <user_id> <amount>

📝 EXAMPLE:
/addbalance 123456789 500

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
                return
            
            user_id = int(args[1])
            amount = int(args[2])
            
            if amount <= 0:
                bot.reply_to(message, format_text("❌ Amount must be positive!"))
                return
            
            reseller = db.get_reseller(user_id)
            if reseller:
                current_balance = reseller.get('balance', 0)
                new_balance = current_balance + amount
                db.update_reseller_balance(user_id, new_balance)
                bot.reply_to(message, format_text(f"""
╔════════════════════════════════╗
║       ✅ BALANCE ADDED ✅        ║
╚════════════════════════════════╝

💵 AMOUNT ADDED: ₹{amount}
👤 RESELLER ID: {user_id}
💰 OLD BALANCE: ₹{current_balance}
💰 NEW BALANCE: ₹{new_balance}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
            else:
                bot.reply_to(message, format_text("❌ Reseller not found!"))
        except ValueError:
            bot.reply_to(message, format_text("❌ Invalid input! Please provide numbers."))
        except Exception as e:
            bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))
    
    @bot.message_handler(commands=['resellers'])
    def list_resellers_command(message):
        if not is_owner(message.from_user.id):
            bot.reply_to(message, format_text("❌ Only owners can view resellers list!"))
            return
        
        try:
            resellers = db.get_all_resellers()
            if not resellers:
                bot.reply_to(message, format_text("""
╔════════════════════════════════╗
║        📦 NO RESELLERS          ║
╚════════════════════════════════╝

No resellers found in database.

Use /addreseller to add new resellers.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
                return
            
            text = format_text("╔══════════════════════════════════════╗\n")
            text += format_text("║        📦 RESELLERS LIST 📦          ║\n")
            text += format_text("╚══════════════════════════════════════╝\n\n")
            
            for reseller in resellers:
                text += format_text(f"👤 ID: {reseller.get('user_id')}\n")
                if reseller.get('username'):
                    text += format_text(f"📛 Username: @{reseller.get('username')}\n")
                text += format_text(f"💰 Balance: ₹{reseller.get('balance', 0)}\n")
                
                expiry_date = reseller.get('expiry_date')
                if expiry_date and isinstance(expiry_date, datetime):
                    text += format_text(f"📅 Expiry: {expiry_date.strftime('%Y-%m-%d')}\n")
                else:
                    text += format_text(f"📅 Expiry: Not set\n")
                
                text += format_text(f"🔑 Total Purchased: {reseller.get('total_keys_sold', 0)}\n")
                text += format_text(f"💵 Total Spent: ₹{reseller.get('total_revenue', 0)}\n")
                text += format_text("─" * 38 + "\n\n")
            
            text += format_text("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
            text += format_text("💀 POWERED BY CYBER KING 💀\n")
            text += format_text("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
            
            if len(text) > 4000:
                for i in range(0, len(text), 4000):
                    bot.reply_to(message, text[i:i+4000])
            else:
                bot.reply_to(message, text)
        except Exception as e:
            bot.reply_to(message, format_text(f"❌ Error displaying resellers: {str(e)}"))
    
    @bot.message_handler(commands=['resellerstats'])
    def reseller_stats_command(message):
        if not is_owner(message.from_user.id):
            bot.reply_to(message, format_text("❌ Only owners can view reseller stats!"))
            return
        
        try:
            args = message.text.split()
            if len(args) < 2:
                bot.reply_to(message, format_text("""
╔════════════════════════════════╗
║        📖 USAGE GUIDE          ║
╚════════════════════════════════╝

/resellerstats <user_id>

📝 EXAMPLE:
/resellerstats 123456789

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
                return
            
            user_id = int(args[1])
            stats = db.get_reseller_stats(user_id)
            
            if not stats:
                bot.reply_to(message, format_text(f"""
╔════════════════════════════════╗
║        ❌ NO DATA FOUND         ║
╚════════════════════════════════╝

No data found for reseller {user_id}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
                return
            
            text = format_text(f"""
╔════════════════════════════════╗
║      📊 RESELLER STATS 📊       ║
╚════════════════════════════════╝

👤 USER ID: {user_id}
📛 USERNAME: @{stats.get('username', 'N/A')}

💰 BALANCE: ₹{stats.get('balance', 0)}
🔑 TOTAL KEYS PURCHASED: {stats.get('total_keys_sold', 0)}
💵 TOTAL SPENT: ₹{stats.get('total_revenue', 0)}

📈 BREAKDOWN BY KEY TYPE:
""")
            
            has_sales = False
            breakdown = stats.get('stats', {})
            for key, count in breakdown.items():
                if count > 0:
                    text += format_text(f"  • {key}: {count} keys\n")
                    has_sales = True
            
            if not has_sales:
                text += format_text("  No purchases yet.\n")
            
            text += format_text("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
            
            bot.reply_to(message, text)
        except ValueError:
            bot.reply_to(message, format_text("❌ Invalid user_id! Please provide a number."))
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
                bot.reply_to(message, format_text("""
╔════════════════════════════════╗
║      📊 NO STATS AVAILABLE      ║
╚════════════════════════════════╝

No reseller stats available.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
                return
            
            text = format_text("╔══════════════════════════════════════╗\n")
            text += format_text("║   📊 ALL RESELLERS STATISTICS 📊     ║\n")
            text += format_text("╚══════════════════════════════════════╝\n\n")
            
            for user_id, data in all_stats.items():
                username = data.get('username') if data.get('username') else str(user_id)
                text += format_text(f"👤 {username}\n")
                text += format_text(f"💰 Balance: ₹{data.get('balance', 0)}\n")
                text += format_text(f"🔑 Total Purchased: {data.get('total_keys_sold', 0)} keys\n")
                text += format_text(f"💵 Total Spent: ₹{data.get('total_revenue', 0)}\n")
                
                breakdown = data.get('breakdown', {})
                if breakdown and any(breakdown.values()):
                    text += format_text("📈 Breakdown:\n")
                    for duration, count in breakdown.items():
                        if count > 0:
                            text += format_text(f"  • {duration}: {count}\n")
                text += format_text("─" * 38 + "\n\n")
                
                if len(text) > 3500:
                    bot.reply_to(message, text)
                    text = format_text("")
            
            if text:
                text += format_text("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
                text += format_text("💀 POWERED BY CYBER KING 💀\n")
                text += format_text("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
                bot.reply_to(message, text)
                
        except Exception as e:
            bot.reply_to(message, format_text(f"❌ Error displaying stats: {str(e)}"))
    
    @bot.message_handler(commands=['mystats'])
    def my_stats_command(message):
        if not is_reseller(message.from_user.id):
            bot.reply_to(message, format_text("❌ Only resellers can view their stats!"))
            return
        
        try:
            user_id = message.from_user.id
            stats = db.get_reseller_stats(user_id)
            
            if not stats:
                bot.reply_to(message, format_text("""
╔════════════════════════════════╗
║      📊 NO PURCHASES YET        ║
╚════════════════════════════════╝

No purchases yet!

Use /sell command to buy keys from stock.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""))
                return
            
            text = format_text(f"""
╔════════════════════════════════╗
║       📊 YOUR STATISTICS 📊     ║
╚════════════════════════════════╝

👤 USER: @{stats.get('username', 'N/A')}

💰 BALANCE: ₹{stats.get('balance', 0)}
🔑 TOTAL KEYS PURCHASED: {stats.get('total_keys_sold', 0)}
💵 TOTAL SPENT: ₹{stats.get('total_revenue', 0)}

📈 BREAKDOWN BY KEY TYPE:
""")
            
            has_sales = False
            breakdown = stats.get('stats', {})
            for key, count in breakdown.items():
                if count > 0:
                    text += format_text(f"  • {key}: {count} keys\n")
                    has_sales = True
            
            if not has_sales:
                text += format_text("  No purchases yet.\n")
            
            text += format_text("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
            
            bot.reply_to(message, text)
        except Exception as e:
            bot.reply_to(message, format_text(f"❌ Error: {str(e)}"))
    
    @bot.message_handler(commands=['resellerhelp'])
    def reseller_help_command(message):
        if not is_reseller(message.from_user.id):
            bot.reply_to(message, format_text("❌ Only resellers can use this command!"))
            return
        
        help_text = format_text("""
╔══════════════════════════════════════╗
║       📦 RESELLER HELP MENU 📦        ║
╚══════════════════════════════════════╝

🔹 SELL KEY (From Stock)
/sell <type> <value> - Buy key from stock

🔹 INFORMATION COMMANDS
/stockinfo - Check stock availability
/balance - Check your balance
/stock - View available keys
/mystats - View your sales statistics

📝 EXAMPLES:
/sell day 7
/sell hour 5

💰 HOW IT WORKS:
• Check stock using /stockinfo
• Use /sell to buy key from stock
• Price deducted from your balance
• Key sent to you immediately

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💀 POWERED BY CYBER KING 💀
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
        bot.reply_to(message, help_text)

    # ============ SELL CALLBACK HANDLERS ============

    @bot.callback_query_handler(func=lambda call: call.data.startswith('sell_day_') or call.data.startswith('sell_hour_'))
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

print("✅ Reseller handlers registered successfully!")