# handlers/apk.py
import os
import logging
from telegram import Update, InputFile
from telegram.ext import ContextTypes, CommandHandler, ConversationHandler, MessageHandler, filters
from telegram.constants import ChatAction

from utils.decorators import admin_required, master_owner_required
from utils.fonts import heading, smallcaps, vip, format_text
from database import get_current_time

logger = logging.getLogger(__name__)

# Conversation states
WAITING_FOR_APK = 1

def register_apk_handlers(application, db, config):
    """Register all APK management commands"""
    
    # Create apk directory if not exists
    APK_DIR = "apk_files"
    if not os.path.exists(APK_DIR):
        os.makedirs(APK_DIR)
        print(f"✅ Created APK directory: {APK_DIR}")
    
    @master_owner_required
    async def uploadapk_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Upload new APK file - MASTER OWNER ONLY (Conversation mode)"""
        try:
            await update.message.reply_text(
                format_text(
                    f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n"
                    f"     {heading('APK UPLOAD')}\n"
                    f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n\n"
                    f"📝 {smallcaps('Please send me the APK file you want to upload.')}\n\n"
                    f"✅ {smallcaps('Requirements')}:\n"
                    f"├─• {smallcaps('File must be .apk format')}\n"
                    f"├─• {smallcaps('Max size: 50MB')}\n"
                    f"└─• {smallcaps('Only Master Owner can upload')}\n\n"
                    f"⏳ {smallcaps('Waiting for APK file...')}\n"
                    f"💡 {smallcaps('Send /cancel to cancel upload')}\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by CYBER KING')}"
                )
            )
            return WAITING_FOR_APK
        except Exception as e:
            logger.error(f"Uploadapk command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
            return ConversationHandler.END
    
    @master_owner_required
    async def receive_apk_file(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Receive and process the APK file"""
        try:
            user_id = update.effective_user.id
            
            # Check if message has a document
            if not update.message.document:
                await update.message.reply_text(
                    format_text(
                        f"❌ {smallcaps('No file received!')}\n\n"
                        f"{smallcaps('Please send an APK file.')}\n"
                        f"{smallcaps('Use /uploadapk to try again.')}"
                    )
                )
                return ConversationHandler.END
            
            document = update.message.document
            file_name = document.file_name
            
            # Check if file is APK
            if not file_name.lower().endswith('.apk'):
                await update.message.reply_text(
                    format_text(
                        f"❌ {smallcaps('Invalid file format!')}\n\n"
                        f"{smallcaps('Please upload an APK file (.apk extension).')}\n"
                        f"{smallcaps('Use /uploadapk to try again.')}"
                    )
                )
                return ConversationHandler.END
            
            # Check file size (50MB max)
            if document.file_size > 50 * 1024 * 1024:
                await update.message.reply_text(
                    format_text(
                        f"❌ {smallcaps('File too large!')}\n\n"
                        f"{smallcaps('Maximum size is 50MB.')}\n"
                        f"{smallcaps(f'Your file size: {document.file_size / (1024 * 1024):.2f} MB')}\n"
                        f"{smallcaps('Use /uploadapk to try again.')}"
                    )
                )
                return ConversationHandler.END
            
            # Send processing message
            processing_msg = await update.message.reply_text(
                format_text(
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n"
                    f"     {heading('UPLOADING APK...')}\n"
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n\n"
                    f"📱 {smallcaps('FILE')}: {file_name}\n"
                    f"📦 {smallcaps('SIZE')}: {document.file_size / (1024 * 1024):.2f} MB\n\n"
                    f"⏳ {smallcaps('Downloading and saving...')}"
                )
            )
            
            # Send typing action
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id,
                action=ChatAction.UPLOAD_DOCUMENT
            )
            
            # Download the file
            file = await context.bot.get_file(document.file_id)
            
            # Save with proper name
            save_path = os.path.join(APK_DIR, file_name)
            await file.download_to_drive(save_path)
            
            # Get file size
            file_size = os.path.getsize(save_path)
            size_mb = file_size / (1024 * 1024)
            
            # Store in database
            current_time = get_current_time()
            
            # Check if file already exists
            existing = db.db.apk_files.find_one({"file_name": file_name})
            if existing:
                # Delete old file
                old_path = os.path.join(APK_DIR, existing['file_name'])
                if os.path.exists(old_path):
                    os.remove(old_path)
                # Update existing record
                db.db.apk_files.update_one(
                    {"file_name": file_name},
                    {
                        "$set": {
                            "file_id": document.file_id,
                            "file_size": file_size,
                            "size_mb": round(size_mb, 2),
                            "uploaded_by": update.effective_user.id,
                            "uploaded_by_name": update.effective_user.username or str(update.effective_user.id),
                            "uploaded_at": current_time,
                            "is_active": existing.get('is_active', False),
                            "updated": True
                        }
                    }
                )
                is_new = False
                status_msg = "🟡 UPDATED"
            else:
                # Insert new record
                apk_data = {
                    "file_name": file_name,
                    "file_id": document.file_id,
                    "file_size": file_size,
                    "size_mb": round(size_mb, 2),
                    "uploaded_by": update.effective_user.id,
                    "uploaded_by_name": update.effective_user.username or str(update.effective_user.id),
                    "uploaded_at": current_time,
                    "is_active": False,
                    "updated": False
                }
                db.db.apk_files.insert_one(apk_data)
                is_new = True
                status_msg = "🟢 NEW"
            
            # If this is the only APK, set as active
            apk_count = db.db.apk_files.count_documents({})
            if apk_count == 1:
                db.db.apk_files.update_many({}, {"$set": {"is_active": False}})
                db.db.apk_files.update_one({"file_name": file_name}, {"$set": {"is_active": True}})
                status_msg = "🟢 ACTIVE"
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('APK UPLOADED SUCCESSFULLY')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 📱 {smallcaps('FILE')}: {file_name}\n"
                f"│ 📦 {smallcaps('SIZE')}: {size_mb:.2f} MB\n"
                f"│ 👤 {smallcaps('UPLOADED BY')}: @{update.effective_user.username or update.effective_user.id}\n"
                f"│ 🕐 {smallcaps('DATE')}: {current_time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"│ 📊 {smallcaps('STATUS')}: {status_msg}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 {smallcaps('Users can now download using')} /apk\n"
                f"💡 {smallcaps('Use')} /setactiveapk {smallcaps('to change active version')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by CYBER KING')}"
            )
            
            await processing_msg.edit_text(message)
            return ConversationHandler.END
            
        except Exception as e:
            logger.error(f"Receive apk file error: {e}")
            await update.message.reply_text(
                format_text(
                    f"❌ {smallcaps('Error uploading APK')}: {str(e)}\n\n"
                    f"{smallcaps('Please try again with')} /uploadapk"
                )
            )
            return ConversationHandler.END
    
    @master_owner_required
    async def cancel_upload(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Cancel APK upload"""
        await update.message.reply_text(
            format_text(
                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                f"     {heading('UPLOAD CANCELLED')}\n"
                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                f"{smallcaps('APK upload has been cancelled.')}\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by CYBER KING')}"
            )
        )
        return ConversationHandler.END
    
    async def apk_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Download the latest APK file"""
        try:
            user_id = update.effective_user.id
            
            # Check if user is blocked
            if hasattr(db, 'db') and db.db is not None:
                blocked = db.db.blocked_users.find_one({"user_id": user_id}) if 'blocked_users' in db.db.list_collection_names() else None
                if blocked:
                    reason = blocked.get('reason', 'No reason')
                    await update.message.reply_text(
                        format_text(
                            f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                            f"     {heading('YOU ARE BLOCKED')}\n"
                            f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                            f"┌─────────────────────────┐\n"
                            f"│ ⚠️ {smallcaps('You have been blocked')}\n"
                            f"│    {smallcaps('from using this bot!')}\n"
                            f"│\n"
                            f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                            f"└─────────────────────────┘\n\n"
                            f"💡 {smallcaps('Contact admin if you think this is a mistake.')}\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"⚠️ {smallcaps('Powered by CYBER KING')}"
                        )
                    )
                    return
            
            # Get the latest active APK
            latest_apk = db.db.apk_files.find_one(
                {"is_active": True},
                sort=[("uploaded_at", -1)]
            )
            
            if not latest_apk:
                await update.message.reply_text(
                    format_text(
                        f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n"
                        f"     {heading('NO APK AVAILABLE')}\n"
                        f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n\n"
                        f"❌ {smallcaps('No APK file is currently available.')}\n\n"
                        f"{smallcaps('Please contact administrator.')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by CYBER KING')}"
                    )
                )
                return
            
            # Send typing action
            await context.bot.send_chat_action(
                chat_id=update.effective_chat.id,
                action=ChatAction.UPLOAD_DOCUMENT
            )
            
            file_path = os.path.join(APK_DIR, latest_apk['file_name'])
            
            # Check if file exists
            if not os.path.exists(file_path):
                # Try to download from file_id
                try:
                    processing_msg = await update.message.reply_text(
                        format_text(
                            f"🔄 {smallcaps('Downloading APK from server...')}\n"
                            f"⏳ {smallcaps('Please wait...')}"
                        )
                    )
                    file = await context.bot.get_file(latest_apk['file_id'])
                    await file.download_to_drive(file_path)
                    await processing_msg.delete()
                except Exception as e:
                    logger.error(f"Failed to download APK from file_id: {e}")
                    await update.message.reply_text(
                        format_text(
                            f"❌ {smallcaps('APK file not found on server.')}\n"
                            f"{smallcaps('Please contact admin to re-upload.')}"
                        )
                    )
                    return
            
            # Send the APK file
            with open(file_path, 'rb') as f:
                await update.message.reply_document(
                    document=InputFile(f, filename=latest_apk['file_name']),
                    caption=format_text(
                        f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n"
                        f"     {heading('DOWNLOAD APK')}\n"
                        f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 📱 {smallcaps('FILE')}: {latest_apk['file_name']}\n"
                        f"│ 📦 {smallcaps('SIZE')}: {latest_apk.get('size_mb', 0)} MB\n"
                        f"│ 📅 {smallcaps('VERSION')}: {latest_apk.get('uploaded_at').strftime('%Y-%m-%d') if latest_apk.get('uploaded_at') else 'N/A'}\n"
                        f"└─────────────────────────┘\n\n"
                        f"✅ {smallcaps('Click to download!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by CYBER KING')}"
                    )
                )
            
            # Log download
            if 'apk_downloads' in db.db.list_collection_names():
                db.db.apk_downloads.insert_one({
                    "user_id": user_id,
                    "username": update.effective_user.username or str(user_id),
                    "apk_id": latest_apk['_id'],
                    "apk_name": latest_apk['file_name'],
                    "downloaded_at": get_current_time()
                })
            
        except Exception as e:
            logger.error(f"Apk command error: {e}")
            await update.message.reply_text(f"❌ Error downloading APK: {str(e)}")
    
    @master_owner_required
    async def deleteapk_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Delete an APK file - MASTER OWNER ONLY"""
        try:
            if len(context.args) < 1:
                # Show list of available APKs
                apks = list(db.db.apk_files.find().sort("uploaded_at", -1))
                
                if not apks:
                    await update.message.reply_text(
                        format_text(
                            f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n"
                            f"     {heading('NO APK FILES')}\n"
                            f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n\n"
                            f"{smallcaps('No APK files found.')}\n\n"
                            f"{smallcaps('Use')} /uploadapk {smallcaps('to upload an APK file.')}\n\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"⚠️ {smallcaps('Powered by CYBER KING')}"
                        )
                    )
                    return
                
                message = format_text(
                    f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n"
                    f"     {heading('DELETE APK')}\n"
                    f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n\n"
                    f"❌ {smallcaps('Usage')}: /deleteapk <file_name>\n\n"
                    f"{smallcaps('Available APK files')}:\n"
                )
                
                for idx, apk in enumerate(apks, 1):
                    status = "🟢" if apk.get('is_active', False) else "🔴"
                    message += f"{idx}. {status} {apk['file_name']} ({apk.get('size_mb', 0)} MB)\n"
                
                message += format_text(
                    f"\n{smallcaps('Example')}: /deleteapk app_v1.0.apk\n\n"
                    f"⚠️ {smallcaps('This will permanently delete the file!')}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by CYBER KING')}"
                )
                
                await update.message.reply_text(message)
                return
            
            file_name = ' '.join(context.args)
            
            # Find the APK in database
            apk_data = db.db.apk_files.find_one({"file_name": file_name})
            
            if not apk_data:
                await update.message.reply_text(f"❌ APK file '{file_name}' not found!")
                return
            
            # Delete the physical file
            file_path = os.path.join(APK_DIR, file_name)
            if os.path.exists(file_path):
                os.remove(file_path)
            
            # Delete from database
            db.db.apk_files.delete_one({"_id": apk_data['_id']})
            
            # If deleted APK was active, set another as active
            if apk_data.get('is_active', False):
                next_apk = db.db.apk_files.find_one({}, sort=[("uploaded_at", -1)])
                if next_apk:
                    db.db.apk_files.update_one(
                        {"_id": next_apk['_id']},
                        {"$set": {"is_active": True}}
                    )
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('APK DELETED SUCCESSFULLY')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 📱 {smallcaps('FILE')}: {file_name}\n"
                f"│ 👤 {smallcaps('DELETED BY')}: @{update.effective_user.username or update.effective_user.id}\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by CYBER KING')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Deleteapk error: {e}")
            await update.message.reply_text(f"❌ Error deleting APK: {str(e)}")
    
    @master_owner_required
    async def apklist_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """List all uploaded APK files - MASTER OWNER ONLY"""
        try:
            apks = list(db.db.apk_files.find().sort("uploaded_at", -1))
            
            if not apks:
                await update.message.reply_text(
                    format_text(
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n"
                        f"     {heading('NO APK FILES')}\n"
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n\n"
                        f"{smallcaps('No APK files found.')}\n\n"
                        f"{smallcaps('Use')} /uploadapk {smallcaps('to upload an APK file.')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by CYBER KING')}"
                    )
                )
                return
            
            active_count = sum(1 for a in apks if a.get('is_active', False))
            total_downloads = db.db.apk_downloads.count_documents({}) if 'apk_downloads' in db.db.list_collection_names() else 0
            
            message = format_text(
                f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n"
                f"     {heading('APK FILES LIST')}\n"
                f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n\n"
                f"📊 {smallcaps('TOTAL')}: {len(apks)}\n"
                f"🟢 {smallcaps('ACTIVE')}: {active_count}\n"
                f"🔴 {smallcaps('INACTIVE')}: {len(apks) - active_count}\n"
                f"📥 {smallcaps('TOTAL DOWNLOADS')}: {total_downloads}\n\n"
            )
            
            for idx, apk in enumerate(apks[:20], 1):
                status = "🟢" if apk.get('is_active', False) else "🔴"
                uploaded_by = apk.get('uploaded_by_name', 'Unknown')
                uploaded_at = apk.get('uploaded_at')
                date_str = uploaded_at.strftime('%Y-%m-%d') if uploaded_at else 'N/A'
                
                # Get download count for this APK
                download_count = db.db.apk_downloads.count_documents({"apk_name": apk['file_name']}) if 'apk_downloads' in db.db.list_collection_names() else 0
                
                message += (
                    f"{idx}. {status} {apk['file_name']}\n"
                    f"   ├─📦 {smallcaps('SIZE')}: {apk.get('size_mb', 0)} MB\n"
                    f"   ├─👤 {smallcaps('BY')}: @{uploaded_by}\n"
                    f"   ├─📅 {smallcaps('DATE')}: {date_str}\n"
                    f"   └─📥 {smallcaps('DOWNLOADS')}: {download_count}\n\n"
                )
            
            if len(apks) > 20:
                message += f"\n*{smallcaps('And')} {len(apks) - 20} {smallcaps('more files...')}*\n"
            
            message += format_text(
                f"\n━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"💡 {smallcaps('Commands')}:\n"
                f"├─ /uploadapk - {smallcaps('Upload new APK')}\n"
                f"├─ /deleteapk <name> - {smallcaps('Delete APK')}\n"
                f"├─ /setactiveapk <name> - {smallcaps('Set active APK')}\n"
                f"└─ /apk - {smallcaps('Download latest APK')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by CYBER KING')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Apklist error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @master_owner_required
    async def setactiveapk_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Set which APK is active (users will download this one) - MASTER OWNER ONLY"""
        try:
            if len(context.args) < 1:
                # Show list of available APKs
                apks = list(db.db.apk_files.find().sort("uploaded_at", -1))
                
                if not apks:
                    await update.message.reply_text(
                        format_text(
                            f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n"
                            f"     {heading('NO APK FILES')}\n"
                            f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n\n"
                            f"{smallcaps('No APK files found.')}\n\n"
                            f"{smallcaps('Use')} /uploadapk {smallcaps('to upload an APK file.')}"
                        )
                    )
                    return
                
                message = format_text(
                    f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n"
                    f"     {heading('SET ACTIVE APK')}\n"
                    f"📱━━━━━━━━━━━━━━━━━━━━━━━📱\n\n"
                    f"❌ {smallcaps('Usage')}: /setactiveapk <file_name>\n\n"
                    f"{smallcaps('Available APK files')}:\n"
                )
                
                for idx, apk in enumerate(apks, 1):
                    current = " ✅ ACTIVE" if apk.get('is_active', False) else ""
                    message += f"{idx}. {apk['file_name']} ({apk.get('size_mb', 0)} MB){current}\n"
                
                message += format_text(
                    f"\n{smallcaps('Example')}: /setactiveapk app_v1.0.apk\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by CYBER KING')}"
                )
                
                await update.message.reply_text(message)
                return
            
            file_name = ' '.join(context.args)
            
            # Find the APK
            apk_data = db.db.apk_files.find_one({"file_name": file_name})
            
            if not apk_data:
                await update.message.reply_text(f"❌ APK file '{file_name}' not found!")
                return
            
            # Set all APKs to inactive
            db.db.apk_files.update_many(
                {},
                {"$set": {"is_active": False}}
            )
            
            # Set this APK to active
            db.db.apk_files.update_one(
                {"_id": apk_data['_id']},
                {"$set": {"is_active": True, "activated_at": get_current_time()}}
            )
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('ACTIVE APK SET')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 📱 {smallcaps('ACTIVE APK')}: {file_name}\n"
                f"│ 👤 {smallcaps('SET BY')}: @{update.effective_user.username or update.effective_user.id}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 {smallcaps('Users will now download this version when using')} /apk\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by CYBER KING')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Setactiveapk error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Create conversation handler for upload
    upload_conv_handler = ConversationHandler(
        entry_points=[CommandHandler("uploadapk", uploadapk_command)],
        states={
            WAITING_FOR_APK: [MessageHandler(filters.Document.ALL, receive_apk_file)],
        },
        fallbacks=[CommandHandler("cancel", cancel_upload)],
    )
    
    # Register handlers
    application.add_handler(upload_conv_handler)
    application.add_handler(CommandHandler("apk", apk_command))
    application.add_handler(CommandHandler("deleteapk", deleteapk_command))
    application.add_handler(CommandHandler("apklist", apklist_command))
    application.add_handler(CommandHandler("setactiveapk", setactiveapk_command))
    
    print("✅ APK handlers registered successfully")