import random
import string
import subprocess
import os
from telegram import Update, ReplyKeyboardMarkup, ReplyKeyboardRemove
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

# List of authorized user IDs (replace with your actual Telegram user ID)
AUTHORIZED_USERS = [6479495033]  # Change this to your actual Telegram user ID

# Function to check if user is authorized
def is_authorized(user_id):
    return user_id in AUTHORIZED_USERS

# Function to generate random name with 5 letters
def generate_random_name(length=5):
    return ''.join(random.choices(string.ascii_lowercase, k=length))

# Function to generate variations of a Gmail address with exactly two dots
def generate_gmail_dot_variations(gmail: str, count: int = 50):
    try:
        if '@' not in gmail:
            return ["Invalid email format. Please include '@' in your email."]
            
        local, domain = gmail.split('@')
        
        if domain != 'gmail.com':
            return ["This bot works only with Gmail addresses."]
        
        variations = set()
        n = len(local)

        # Generate variations with exactly two dots
        for i in range(1, n):
            for j in range(i + 1, n + 1):
                variation = local[:i] + '.' + local[i:j] + '.' + local[j:] + '@' + domain
                variations.add(variation)
                if len(variations) >= count:
                    break
            if len(variations) >= count:
                break

        return list(variations)[:count]
    except Exception as e:
        return [f"Error: {str(e)}"]

# Function to generate variations using the + (random name) method
def generate_gmail_plus_variations(gmail: str, count: int = 50):
    try:
        if '@' not in gmail:
            return ["Invalid email format. Please include '@' in your email."]
            
        local, domain = gmail.split('@')

        if domain != 'gmail.com':
            return ["This bot works only with Gmail addresses."]

        variations = set()

        for _ in range(count):
            random_name = generate_random_name()
            variation = f"{local}+{random_name}@{domain}"
            variations.add(variation)

        return list(variations)
    except Exception as e:
        return [f"Error: {str(e)}"]

# Main keyboard
def get_main_keyboard():
    keyboard = [
        ["📧 Generate Email", "🔧 Terminal"],
        ["ℹ️ Help", "🚫 Cancel"]
    ]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, one_time_keyboard=False)

# Method selection keyboard
def get_method_keyboard():
    keyboard = [
        ["🔸 Dot Method", "➕ Plus Method"],
        ["⬅️ Back", "🚫 Cancel"]
    ]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, one_time_keyboard=True)

# Terminal keyboard
def get_terminal_keyboard():
    keyboard = [
        ["📁 PWD", "📋 LS"],
        ["🖥️ System Info", "📊 Processes"],
        ["⬅️ Back", "🚫 Exit Terminal"]
    ]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, one_time_keyboard=False)

# Start command
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    welcome_text = (
        "🤖 Welcome to Multi-Function Bot!\n\n"
        "Choose an option:\n\n"
        "📧 Generate Email - Create Gmail variations\n\n"
        "🔧 Terminal - Execute commands\n\n"
        "ℹ️ Help - Get help\n\n"
        "🚫 Cancel - Cancel operation"
    )
    
    await update.message.reply_text(
        welcome_text,
        reply_markup=get_main_keyboard()
    )

# Help command
async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    help_text = (
        "🤖 Bot Help\n\n"
        "📧 Generate Email Variations:\n"
        "• Enter your Gmail address\n"
        "• Choose Dot or Plus method\n"
        "• Get 50 variations\n\n"
        "🔧 Terminal Access:\n"
        "• Execute system commands\n"
        "• Use buttons for common commands\n"
        "• Type any command directly\n\n"
        "Authorized users only for terminal access!"
    )
    await update.message.reply_text(
        help_text,
        reply_markup=get_main_keyboard()
    )

# Handle main menu
async def handle_main_menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    
    if text == "📧 Generate Email":
        await update.message.reply_text(
            "Please enter your Gmail address:",
            reply_markup=ReplyKeyboardRemove()
        )
        context.user_data['waiting_for'] = 'email'
        
    elif text == "🔧 Terminal":
        user_id = update.effective_user.id
        if not is_authorized(user_id):
            await update.message.reply_text(
                "❌ Unauthorized! Terminal access denied.",
                reply_markup=get_main_keyboard()
            )
            return
            
        await update.message.reply_text(
            "🔧 Terminal Access Activated!\n\n"
            "Use buttons or type commands directly.\n"
            "Be careful with commands!",
            reply_markup=get_terminal_keyboard()
        )
        context.user_data['waiting_for'] = 'terminal'
        
    elif text == "ℹ️ Help":
        await help_command(update, context)
        
    elif text == "🚫 Cancel":
        await update.message.reply_text(
            "Operation cancelled.",
            reply_markup=get_main_keyboard()
        )
        context.user_data.clear()

# Handle email input
async def handle_email_input(update: Update, context: ContextTypes.DEFAULT_TYPE):
    email = update.message.text.strip()
    
    if '@' not in email:
        await update.message.reply_text(
            "Invalid email format. Please enter a valid Gmail address:",
            reply_markup=ReplyKeyboardRemove()
        )
        return
        
    context.user_data['email'] = email
    await update.message.reply_text(
        f"Email received: {email}\nNow choose method:",
        reply_markup=get_method_keyboard()
    )
    context.user_data['waiting_for'] = 'method'

# Handle method selection
async def handle_method_selection(update: Update, context: ContextTypes.DEFAULT_TYPE):
    method = update.message.text
    email = context.user_data.get('email')
    
    if not email:
        await update.message.reply_text(
            "No email found. Please start over.",
            reply_markup=get_main_keyboard()
        )
        context.user_data.clear()
        return
        
    if method == "⬅️ Back":
        await update.message.reply_text(
            "Returning to main menu...",
            reply_markup=get_main_keyboard()
        )
        context.user_data.clear()
        return
        
    if method == "🚫 Cancel":
        await update.message.reply_text(
            "Operation cancelled.",
            reply_markup=get_main_keyboard()
        )
        context.user_data.clear()
        return
    
    # Show generating message
    generating_msg = await update.message.reply_text("🔄 Generating variations...")
    
    # Generate variations
    if method == "🔸 Dot Method":
        variations = generate_gmail_dot_variations(email, 50)
        method_name = "Dot"
    else:  # Plus Method
        variations = generate_gmail_plus_variations(email, 50)
        method_name = "Plus"
    
    # Delete generating message
    await context.bot.delete_message(
        chat_id=update.effective_chat.id,
        message_id=generating_msg.message_id
    )
    
    if not variations or (len(variations) == 1 and variations[0].startswith("Error")):
        error_msg = variations[0] if variations else "Unknown error"
        await update.message.reply_text(
            f"❌ Failed: {error_msg}",
            reply_markup=get_main_keyboard()
        )
    else:
        # Send variations in chunks
        response = f"✅ Generated {len(variations)} variations using {method_name} method:\n\n"
        
        # Send first message with count
        await update.message.reply_text(response)
        
        # Send variations in chunks of 10
        for i in range(0, len(variations), 10):
            chunk = variations[i:i+10]
            variations_text = "\n".join([f"{i+1}. {v}" for i, v in enumerate(chunk, i+1)])
            await update.message.reply_text(variations_text)
        
        await update.message.reply_text(
            "🎉 Generation complete!",
            reply_markup=get_main_keyboard()
        )
    
    context.user_data.clear()

# Handle terminal commands
async def handle_terminal_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not is_authorized(user_id):
        await update.message.reply_text("❌ Unauthorized!")
        return
        
    command_text = update.message.text
    
    # Handle keyboard buttons
    if command_text == "⬅️ Back":
        await update.message.reply_text(
            "Returning to main menu...",
            reply_markup=get_main_keyboard()
        )
        context.user_data.clear()
        return
        
    elif command_text == "🚫 Exit Terminal":
        await update.message.reply_text(
            "Terminal session ended.",
            reply_markup=get_main_keyboard()
        )
        context.user_data.clear()
        return
        
    elif command_text == "📁 PWD":
        command = "pwd"
    elif command_text == "📋 LS":
        command = "ls -la"
    elif command_text == "🖥️ System Info":
        command = "uname -a && echo '---' && whoami && echo '---' && df -h"
    elif command_text == "📊 Processes":
        command = "ps aux | head -10"
    else:
        # Custom command
        command = command_text
    
    # Execute command
    await execute_terminal_command(update, context, command)

# Execute terminal command
async def execute_terminal_command(update: Update, context: ContextTypes.DEFAULT_TYPE, command: str):
    # Show typing action
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    
    try:
        # Execute command with timeout
        result = subprocess.run(
            command, 
            shell=True, 
            capture_output=True, 
            text=True, 
            timeout=30
        )
        
        # Build response - NO MARKDOWN
        response = f"💻 Command: {command}\n\n"
        
        if result.returncode == 0:
            response += "✅ Success!\n\n"
            if result.stdout:
                output = result.stdout.strip()
                if len(output) > 3000:
                    output = output[:3000] + "\n... (truncated)"
                response += f"Output:\n{output}"
            else:
                response += "No output"
        else:
            response += "❌ Failed!\n\n"
            if result.stderr:
                error = result.stderr.strip()
                if len(error) > 3000:
                    error = error[:3000] + "\n... (truncated)"
                response += f"Error:\n{error}"
            else:
                response += "No error message"
                
    except subprocess.TimeoutExpired:
        response = f"❌ Timeout: {command}\nTook longer than 30 seconds"
    except Exception as e:
        response = f"❌ Error: {command}\n{str(e)}"
    
    # Send response WITHOUT Markdown
    await update.message.reply_text(response, reply_markup=get_terminal_keyboard())

# Handle all messages
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message.text in ["📧 Generate Email", "🔧 Terminal", "ℹ️ Help", "🚫 Cancel"]:
        await handle_main_menu(update, context)
        
    elif update.message.text in ["🔸 Dot Method", "➕ Plus Method", "⬅️ Back", "🚫 Cancel"]:
        await handle_method_selection(update, context)
        
    elif update.message.text in ["📁 PWD", "📋 LS", "🖥️ System Info", "📊 Processes", "⬅️ Back", "🚫 Exit Terminal"]:
        await handle_terminal_command(update, context)
        
    else:
        # Check what we're waiting for
        waiting_for = context.user_data.get('waiting_for')
        
        if waiting_for == 'email':
            await handle_email_input(update, context)
        elif waiting_for == 'terminal':
            await handle_terminal_command(update, context)
        else:
            await update.message.reply_text(
                "Please use the keyboard buttons to navigate.",
                reply_markup=get_main_keyboard()
            )

# Cancel command
async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Operation cancelled.",
        reply_markup=get_main_keyboard()
    )
    context.user_data.clear()

# Error handler
async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    print(f"Error: {context.error}")
    try:
        await update.message.reply_text(
            "❌ An error occurred. Please try again.",
            reply_markup=get_main_keyboard()
        )
    except:
        pass

# Main function
def main():
    token = "7303065907:AAF-fyzHCU3qG1ZVJDg_4CvyNfQEIDg2Btk"
    
    app = ApplicationBuilder().token(token).build()
    
    # Add error handler
    app.add_error_handler(error_handler)
    
    # Add handlers
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("cancel", cancel))
    
    # Message handler for everything
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    print("Bot is running with keyboard interface...")
    app.run_polling()

if __name__ == '__main__':
    main()
