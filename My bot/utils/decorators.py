from functools import wraps
from telegram import Update
from telegram.ext import ContextTypes

ADMIN_IDS = []
MASTER_OWNER_ID = None

def set_admin_ids(ids):
    global ADMIN_IDS
    ADMIN_IDS = ids

def set_master_owner_id(owner_id):
    global MASTER_OWNER_ID
    MASTER_OWNER_ID = owner_id

def admin_required(func):
    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args, **kwargs):
        user_id = update.effective_user.id
        if user_id not in ADMIN_IDS:
            await update.message.reply_text("❌ You are not authorized to use this command.")
            return
        return await func(update, context, *args, **kwargs)
    return wrapper

def master_owner_required(func):
    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args, **kwargs):
        user_id = update.effective_user.id
        if user_id != MASTER_OWNER_ID:
            await update.message.reply_text(
                "❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                "     ACCESS DENIED\n"
                "❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                "Only the Master Owner can use this command!\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ Powered by ALL IN ONE "
            )
            return
        return await func(update, context, *args, **kwargs)
    return wrapper

def owner_or_admin_required(func):
    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args, **kwargs):
        user_id = update.effective_user.id
        if user_id not in ADMIN_IDS:
            await update.message.reply_text(
                "❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                "     ACCESS DENIED\n"
                "❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                "You are not authorized to use this command.\n"
                "Owner/Admin access required!\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ Powered by ALL IN ONE "
            )
            return
        return await func(update, context, *args, **kwargs)
    return wrapper

def reseller_or_admin_required(db):
    def decorator(func):
        @wraps(func)
        async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args, **kwargs):
            user_id = update.effective_user.id
            if user_id not in ADMIN_IDS and not db.is_reseller(user_id):
                await update.message.reply_text(
                    "❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                    "     ACCESS DENIED\n"
                    "❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                    "You are not authorized to use this command.\n"
                    "Reseller or Admin access required!\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ Powered by ALL IN ONE "
                )
                return
            return await func(update, context, *args, **kwargs)
        return wrapper
    return decorator