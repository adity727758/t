import random
import string
import subprocess
import os
from telegram import Update, ReplyKeyboardMarkup, ReplyKeyboardRemove
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ConversationHandler
from telegram.ext import ContextTypes

# Define states for the conversation
GMAIL, METHOD, TERMINAL = range(3)

# List of authorized user IDs (replace with your actual Telegram user ID)
AUTHORIZED_USERS = [6479495033]  # Change this to your Telegram user ID

# Function to check if user is authorized
def is_authorized(user_id):
    return user_id in AUTHORIZED_USERS

# Function to generate random name with 5 letters
def generate_random_name(length=5):
    return ''.join(random.choices(string.ascii_lowercase, k=length))

# Function to generate variations of a Gmail address with exactly two dots
def generate_gmail_dot_variations(gmail: str, count: int = 50):
    local, domain = gmail.split('@')
    
    if domain != 'gmail.com':
        return ["This bot works only with Gmail addresses."]
    
    variations = set()  # Use a set to avoid duplicates
    n = len(local)

    # Generate variations with exactly two dots
    for i in range(1, n):  # First dot can be placed from position 1 to n-1
        for j in range(i + 1, n + 1):  # Second dot must be after the first dot
            variation = local[:i] + '.' + local[i:j] + '.' + local[j:] + '@' + domain
            variations.add(variation)
            if len(variations) >= count:  # Stop generating if we have enough variations
                break
        if len(variations) >= count:
            break

    return list(variations)[:count]  # Return only the requested number of variations

# Function to generate variations using the + (random name) method
def generate_gmail_plus_variations(gmail: str, count: int = 50):
    local, domain = gmail.split('@')

    if domain != 'gmail.com':
        return ["This bot works only with Gmail addresses."]

    variations = set()  # Use a set to avoid duplicates

    for _ in range(count):
        random_name = generate_random_name()
        variation = f"{local}+{random_name}@{domain}"
        variations.add(variation)

    return list(variations)  # Return all generated variations

# Escape special characters for MarkdownV2
def escape_markdown_v2(text: str) -> str:
    # Escape characters as per MarkdownV2 rules
    return text.replace('.', '\\.').replace('-', '\\-').replace('+', '\\+').replace('@', '\\@').replace('_', '\\_')

# Main keyboard
def get_main_keyboard():
    keyboard = [
        ["📧 Generate Email Variations", "🔧 Terminal Access"],
        ["❓ Help", "❌ Cancel"]
    ]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, one_time_keyboard=False)

# Method selection keyboard
def get_method_keyboard():
    keyboard = [
        ["🔸 Dot Method", "➕ Plus Method"],
        ["↩️ Back to Main Menu", "❌ Cancel"]
    ]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, one_time_keyboard=True)

# Terminal keyboard
def get_terminal_keyboard():
    keyboard = [
        ["📁 Current Directory", "📋 List Files"],
        ["🔄 System Info", "📊 Process List"],
        ["↩️ Back to Main Menu", "❌ Exit Terminal"]
    ]
    return ReplyKeyboardMarkup(keyboard, resize_keyboard=True, one_time_keyboard=False)

# Start command to welcome users
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    welcome_text = (
        "🤖 **Welcome to Multi-Function Bot!**\n\n"
        "Choose an option from the keyboard below:\n\n"
        "📧 **Generate Email Variations** - Create Gmail variations\n"
        "🔧 **Terminal Access** - Execute terminal commands\n\n"
        "Select your desired function:"
    )
    
    await update.message.reply_text(
        welcome_text,
        reply_markup=get_main_keyboard(),
        parse_mode='Markdown'
    )
    return ConversationHandler.END

# Handle main menu options
async def handle_main_menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    choice = update.message.text
    
    if choice == "📧 Generate Email Variations":
        await update.message.reply_text(
            "📧 **Gmail Variation Generator**\n\n"
            "Please enter your Gmail address:",
            reply_markup=ReplyKeyboardRemove()
        )
        return GMAIL
        
    elif choice == "🔧 Terminal Access":
        user_id = update.effective_user.id
        if not is_authorized(user_id):
            await update.message.reply_text(
                "❌ **Unauthorized Access**\n\n"
                "You are not authorized to use terminal commands.",
                reply_markup=get_main_keyboard()
            )
            return ConversationHandler.END
            
        await update.message.reply_text(
            "🔧 **Terminal Access Activated**\n\n"
            "You can now execute terminal commands.\n"
            "Use the keyboard below for quick commands or type any terminal command.\n\n"
            "⚠️ **Warning**: Be careful with the commands you execute!",
            reply_markup=get_terminal_keyboard()
        )
        return TERMINAL
        
    elif choice == "❓ Help":
        help_text = (
            "🤖 **Bot Help**\n\n"
            "📧 **Generate Email Variations**\n"
            "   - Create multiple Gmail variations using:\n"
            "   • 🔸 Dot Method: Adds dots in the local part\n"
            "   • ➕ Plus Method: Adds random text after +\n\n"
            "🔧 **Terminal Access**\n"
            "   - Execute system commands (Authorized users only)\n"
            "   - Use keyboard for common commands\n"
            "   - Type any terminal command directly\n\n"
            "❌ **Cancel** - Return to main menu"
        )
        await update.message.reply_text(
            help_text,
            reply_markup=get_main_keyboard(),
            parse_mode='Markdown'
        )
        return ConversationHandler.END
        
    elif choice == "❌ Cancel":
        await update.message.reply_text(
            "Operation cancelled.",
            reply_markup=get_main_keyboard()
        )
        return ConversationHandler.END

# Function to handle the Gmail input
async def handle_gmail(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data['gmail'] = update.message.text  # Store the Gmail address
    await update.message.reply_text(
        "✅ **Gmail address received!**\n\n"
        "Now choose the generation method:",
        reply_markup=get_method_keyboard()
    )
    return METHOD  # Move to the next step

# Function to handle the method input and generate 50 variations
async def handle_method(update: Update, context: ContextTypes.DEFAULT_TYPE):
    method_text = update.message.text
    gmail_address = context.user_data['gmail']  # Retrieve the stored Gmail address
    
    if method_text == "↩️ Back to Main Menu":
        await update.message.reply_text(
            "Returning to main menu...",
            reply_markup=get_main_keyboard()
        )
        return ConversationHandler.END
        
    elif method_text == "❌ Cancel":
        await update.message.reply_text(
            "Operation cancelled.",
            reply_markup=get_main_keyboard()
        )
        return ConversationHandler.END
    
    # Determine method based on button text
    if method_text == "🔸 Dot Method":
        method = 'dot'
        method_name = "Dot Method"
    elif method_text == "➕ Plus Method":
        method = '+'
        method_name = "Plus Method"
    else:
        await update.message.reply_text(
            "Please select a valid method from the keyboard.",
            reply_markup=get_method_keyboard()
        )
        return METHOD

    # Show generating message
    generating_msg = await update.message.reply_text(
        f"🔄 Generating variations using {method_name}..."
    )

    # Generate 50 variations based on the chosen method
    if method == 'dot':
        variations = generate_gmail_dot_variations(gmail_address, count=50)
    else:  # method == '+'
        variations = generate_gmail_plus_variations(gmail_address, count=50)

    # Delete the generating message
    await context.bot.delete_message(
        chat_id=update.effective_chat.id,
        message_id=generating_msg.message_id
    )

    if not variations:
        await update.message.reply_text(
            "❌ No variations generated. Please check your Gmail address.",
            reply_markup=get_main_keyboard()
        )
    else:
        # Format variations for MarkdownV2 with proper escaping
        response = f"✅ **Generated {len(variations)} variations using {method_name}:**\n\n"
        response += '\n'.join(f"`{escape_markdown_v2(variation)}`" for variation in variations)
        
        # Split long messages if needed
        if len(response) > 4000:
            parts = [response[i:i+4000] for i in range(0, len(response), 4000)]
            for part in parts:
                await update.message.reply_text(part, parse_mode='MarkdownV2')
        else:
            await update.message.reply_text(response, parse_mode='MarkdownV2')
        
        await update.message.reply_text(
            "🎉 **Generation complete!**\n\n"
            "What would you like to do next?",
            reply_markup=get_main_keyboard()
        )

    return ConversationHandler.END

# Terminal command handler
async def terminal_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    
    if not is_authorized(user_id):
        await update.message.reply_text(
            "❌ Unauthorized access. You are not allowed to use terminal commands.",
            reply_markup=get_main_keyboard()
        )
        return ConversationHandler.END
    
    await update.message.reply_text(
        "🔧 **Terminal Access Activated**\n\n"
        "You can now execute terminal commands.\n"
        "Use the keyboard below for quick commands or type any terminal command.\n\n"
        "⚠️ **Warning**: Be careful with the commands you execute!",
        reply_markup=get_terminal_keyboard()
    )
    return TERMINAL

# Function to handle terminal keyboard commands
async def handle_terminal_keyboard(update: Update, context: ContextTypes.DEFAULT_TYPE):
    command_text = update.message.text
    user_id = update.effective_user.id
    
    if not is_authorized(user_id):
        await update.message.reply_text("❌ Unauthorized access.")
        return ConversationHandler.END
    
    if command_text == "↩️ Back to Main Menu":
        await update.message.reply_text(
            "Returning to main menu...",
            reply_markup=get_main_keyboard()
        )
        return ConversationHandler.END
        
    elif command_text == "❌ Exit Terminal":
        await update.message.reply_text(
            "Terminal session ended.",
            reply_markup=get_main_keyboard()
        )
        return ConversationHandler.END
    
    # Map keyboard buttons to commands
    command_map = {
        "📁 Current Directory": "pwd",
        "📋 List Files": "ls -la",
        "🔄 System Info": "uname -a",
        "📊 Process List": "ps aux | head -20"
    }
    
    if command_text in command_map:
        command = command_map[command_text]
        await execute_terminal_command(update, context, command)
    else:
        # If it's not a keyboard command, treat it as a custom terminal command
        await execute_terminal_command(update, context, command_text)
    
    return TERMINAL

# Function to execute terminal commands
async def execute_terminal_command(update: Update, context: ContextTypes.DEFAULT_TYPE, command: str):
    # Show typing action
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    
    try:
        # Execute the command
        result = subprocess.run(
            command, 
            shell=True, 
            capture_output=True, 
            text=True, 
            timeout=30  # 30 second timeout
        )
        
        # Prepare response
        response = f"💻 **Command:** `{command}`\n\n"
        
        if result.returncode == 0:
            response += "✅ **Execution successful!**\n\n"
            if result.stdout:
                # Truncate very long output
                output = result.stdout.strip()
                if len(output) > 3000:
                    output = output[:3000] + "\n\n... (output truncated)"
                response += f"📋 **Output:**\n```\n{output}\n```"
            else:
                response += "No output."
        else:
            response += "❌ **Execution failed!**\n\n"
            if result.stderr:
                error = result.stderr.strip()
                if len(error) > 3000:
                    error = error[:3000] + "\n\n... (error truncated)"
                response += f"📋 **Error:**\n```\n{error}\n```"
            else:
                response += "No error message."
                
    except subprocess.TimeoutExpired:
        response = f"❌ **Command timed out:** `{command}`\nExecution took longer than 30 seconds."
    except Exception as e:
        response = f"❌ **Error executing command:** `{command}`\nError: {str(e)}"
    
    # Send the response
    await update.message.reply_text(response, parse_mode='MarkdownV2', reply_markup=get_terminal_keyboard())

# Function to cancel any operation
async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Operation cancelled.",
        reply_markup=get_main_keyboard()
    )
    return ConversationHandler.END

# Handle unknown commands
async def unknown(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Sorry, I didn't understand that command. Please use the keyboard buttons.",
        reply_markup=get_main_keyboard()
    )

# Main function to run the bot
def main():
    token = "7303065907:AAF-fyzHCU3qG1ZVJDg_4CvyNfQEIDg2Btk"  # Replace with your bot token

    # Create the application
    app = ApplicationBuilder().token(token).build()

    # Set up the conversation handler for Gmail operations
    gmail_conv_handler = ConversationHandler(
        entry_points=[
            MessageHandler(filters.Text(["📧 Generate Email Variations"]), handle_main_menu)
        ],
        states={
            GMAIL: [MessageHandler(filters.TEXT & ~filters.COMMAND, handle_gmail)],
            METHOD: [MessageHandler(filters.TEXT & ~filters.COMMAND, handle_method)],
        },
        fallbacks=[
            CommandHandler("cancel", cancel),
            MessageHandler(filters.Text(["❌ Cancel", "↩️ Back to Main Menu"]), cancel)
        ]
    )

    # Set up the conversation handler for terminal operations
    terminal_conv_handler = ConversationHandler(
        entry_points=[
            MessageHandler(filters.Text(["🔧 Terminal Access"]), handle_main_menu),
            CommandHandler("terminal", terminal_start)
        ],
        states={
            TERMINAL: [MessageHandler(filters.TEXT & ~filters.COMMAND, handle_terminal_keyboard)],
        },
        fallbacks=[
            CommandHandler("cancel", cancel),
            MessageHandler(filters.Text(["❌ Cancel", "↩️ Back to Main Menu", "❌ Exit Terminal"]), cancel)
        ]
    )

    # Add all handlers to the application
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("cancel", cancel))
    app.add_handler(gmail_conv_handler)
    app.add_handler(terminal_conv_handler)
    
    # Main menu handler
    app.add_handler(MessageHandler(filters.Text([
        "📧 Generate Email Variations", 
        "🔧 Terminal Access", 
        "❓ Help", 
        "❌ Cancel"
    ]), handle_main_menu))
    
    # Unknown command handler
    app.add_handler(MessageHandler(filters.ALL, unknown))

    # Start the bot
    print("Bot is running with keyboard interface...")
    app.run_polling()

if __name__ == '__main__':
    main()
