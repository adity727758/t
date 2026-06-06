import logging
from telegram import Update
from telegram.ext import ContextTypes, CommandHandler

from utils.decorators import master_owner_required
from utils.fonts import heading, smallcaps, vip, format_text

logger = logging.getLogger(__name__)

def register_owner_handlers(application, db, config):
    """Register all owner management commands"""
    
    @master_owner_required
    async def addowner_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Add a new owner (without hosting permissions by default)"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n"
                        f"     {heading('ADD NEW OWNER')}\n"
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n\n"
                        f"❌ {smallcaps('Usage')}: /addowner <user_id>\n\n"
                        f"{smallcaps('Example')}: /addowner 123456789\n\n"
                        f"📝 {smallcaps('Details')}:\n"
                        f"├─• {smallcaps('New owner gets ALL admin permissions')}\n"
                        f"├─• {smallcaps('EXCEPT hosting commands (only Master Owner can host)')}\n"
                        f"├─• {smallcaps('Only MASTER OWNER can add/remove owners')}\n"
                        f"└─• {smallcaps('Master Owner ID is set in .env file')}\n\n"
                        f"⚠️ {smallcaps('Use carefully!')}"
                    )
                )
                return
            
            user_id = int(context.args[0])
            username = context.args[1] if len(context.args) > 1 else None
            
            # Check if already an admin
            if user_id in config.ADMIN_IDS:
                await update.message.reply_text("❌ This user is already an owner/admin!")
                return
            
            # Add to ADMIN_IDS
            config.ADMIN_IDS.append(user_id)
            
            from database import get_current_time
            current_time = get_current_time()
            
            # Store in database for persistence
            db.db.owners.update_one(
                {"user_id": user_id},
                {
                    "$set": {
                        "user_id": user_id,
                        "username": username,
                        "added_by": update.effective_user.id,
                        "added_by_name": update.effective_user.username or str(update.effective_user.id),
                        "added_at": current_time,
                        "can_host": False  # Hosting access only for Master Owner
                    }
                },
                upsert=True
            )
            
            # Update the decorator's ADMIN_IDS
            from utils.decorators import set_admin_ids
            set_admin_ids(config.ADMIN_IDS)
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('NEW OWNER ADDED')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                f"│ 👤 {smallcaps('USERNAME')}: @{username or user_id}\n"
                f"│ 👑 {smallcaps('ROLE')}: {smallcaps('OWNER')}\n"
                f"│ 🚫 {smallcaps('HOSTING ACCESS')}: {smallcaps('DISABLED')}\n"
                f"│ 🕐 {smallcaps('ADDED AT')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"│ 👑 {smallcaps('ADDED BY')}: {smallcaps('Master Owner')}\n"
                f"└─────────────────────────┘\n\n"
                f"📝 {smallcaps('The new owner can use ALL admin commands EXCEPT')}:\n"
                f"├─• /host, /myhosts, /stopbot, /startbot, /delbot, /allhosts\n"
                f"└─• {smallcaps('Hosting commands are only for Master Owner')}\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
            # Notify the new owner
            try:
                await context.bot.send_message(
                    user_id,
                    format_text(
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n"
                        f"     {heading('PROMOTED TO OWNER')}\n"
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 🎉 {smallcaps('Congratulations!')}\n"
                        f"│ {smallcaps('You have been promoted to OWNER!')}\n"
                        f"│\n"
                        f"│ 👑 {smallcaps('Role')}: {smallcaps('Owner')}\n"
                        f"│ ✅ {smallcaps('You can use ALL admin commands')}\n"
                        f"│ 🚫 {smallcaps('EXCEPT: Hosting commands')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"📱 {smallcaps('YOUR PERMISSIONS')}:\n"
                        f"├─🔹 /approve, /disapprove, /users, /stats\n"
                        f"├─🔹 /addreseller, /removereseller, /resellers\n"
                        f"├─🔹 /addbalance, /resellerbalance, /setresellerexpiry\n"
                        f"├─🔹 /addpersonal, /removepersonal, /allpersonal\n"
                        f"├─🔹 /resettrial, /resetalltrial, /trialusers\n"
                        f"├─🔹 /creferral, /referrallist, /referralstats\n"
                        f"├─🔹 /broadcast, /broadcast_test, /broadcast_status\n"
                        f"└─🔹 /addgroup, /removegroup, /groups\n\n"
                        f"🚫 {smallcaps('HOSTING COMMANDS (Master Owner only)')}:\n"
                        f"├─• /host, /myhosts, /stopbot, /startbot, /delbot, /allhosts\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
            except Exception as e:
                logger.error(f"Failed to notify new owner: {e}")
            
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID!")
        except Exception as e:
            logger.error(f"Addowner error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @master_owner_required
    async def removeowner_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Remove an owner"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n"
                        f"     {heading('REMOVE OWNER')}\n"
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n\n"
                        f"❌ {smallcaps('Usage')}: /removeowner <user_id>\n\n"
                        f"{smallcaps('Example')}: /removeowner 123456789\n\n"
                        f"⚠️ {smallcaps('You cannot remove the Master Owner!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            user_id = int(context.args[0])
            
            # Cannot remove master owner
            if user_id == config.MASTER_OWNER_ID:
                await update.message.reply_text("❌ Cannot remove the Master Owner!")
                return
            
            # Check if user is an owner
            if user_id not in config.ADMIN_IDS:
                await update.message.reply_text("❌ This user is not an owner!")
                return
            
            # Remove from ADMIN_IDS
            config.ADMIN_IDS.remove(user_id)
            
            # Remove from database
            db.db.owners.delete_one({"user_id": user_id})
            
            # Update the decorator's ADMIN_IDS
            from utils.decorators import set_admin_ids
            set_admin_ids(config.ADMIN_IDS)
            
            from database import get_current_time
            current_time = get_current_time()
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('OWNER REMOVED')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                f"│ 👑 {smallcaps('ROLE')}: {smallcaps('REVOKED')}\n"
                f"│ 🕐 {smallcaps('REMOVED AT')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
            # Notify the removed owner
            try:
                await context.bot.send_message(
                    user_id,
                    format_text(
                        f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                        f"     {heading('OWNER STATUS REVOKED')}\n"
                        f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                        f"{smallcaps('Your owner permissions have been revoked by Master Owner.')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
            except Exception as e:
                logger.error(f"Failed to notify removed owner: {e}")
            
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID!")
        except Exception as e:
            logger.error(f"Removeowner error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @master_owner_required
    async def ownerslist_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """List all owners"""
        try:
            owners = list(db.db.owners.find().sort("added_at", -1))
            
            # Also include master owner
            master_exists = any(o.get('user_id') == config.MASTER_OWNER_ID for o in owners)
            if not master_exists:
                owners.insert(0, {
                    "user_id": config.MASTER_OWNER_ID,
                    "username": "Master Owner",
                    "added_at": "Original",
                    "can_host": True
                })
            
            if not owners:
                await update.message.reply_text("📭 No owners found.")
                return
            
            from database import make_aware
            message = format_text(
                f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n"
                f"     {heading('OWNERS LIST')}\n"
                f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n\n"
                f"📊 {smallcaps('Total Owners')}: {smallcaps(str(len(owners)))}\n\n"
            )
            
            for idx, owner in enumerate(owners, 1):
                user_id = owner.get('user_id')
                username = owner.get('username', owner.get('added_by_name', 'Unknown'))
                can_host = owner.get('can_host', False)
                added_at = owner.get('added_at')
                
                if user_id == config.MASTER_OWNER_ID:
                    role = "👑 MASTER OWNER"
                    host_status = "✅ FULL ACCESS"
                elif can_host:
                    role = "👑 OWNER"
                    host_status = "✅ CAN HOST"
                else:
                    role = "👑 OWNER"
                    host_status = "🚫 NO HOSTING"
                
                if added_at and added_at != "Original":
                    added_at = make_aware(added_at)
                    time_str = added_at.strftime('%Y-%m-%d %H:%M')
                else:
                    time_str = "Original"
                
                message += (
                    f"{idx}. 👤 @{username}\n"
                    f"   ├─🆔 {user_id}\n"
                    f"   ├─📊 {smallcaps('Role')}: {smallcaps(role)}\n"
                    f"   ├─🔧 {smallcaps('Hosting')}: {smallcaps(host_status)}\n"
                    f"   └─🕐 {smallcaps('Added')}: {smallcaps(time_str)}\n\n"
                )
            
            message += format_text(
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"💡 {smallcaps('Commands')}:\n"
                f"├─ /addowner <id> - {smallcaps('Add owner')}\n"
                f"└─ /removeowner <id> - {smallcaps('Remove owner')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Ownerslist error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @master_owner_required
    async def ownerinfo_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Get information about an owner"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n"
                        f"     {heading('OWNER INFO')}\n"
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n\n"
                        f"❌ {smallcaps('Usage')}: /ownerinfo <user_id>\n\n"
                        f"{smallcaps('Example')}: /ownerinfo 123456789\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            user_id = int(context.args[0])
            
            # Check if master owner
            if user_id == config.MASTER_OWNER_ID:
                await update.message.reply_text(
                    format_text(
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n"
                        f"     {heading('MASTER OWNER INFO')}\n"
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                        f"│ 👑 {smallcaps('ROLE')}: {smallcaps('MASTER OWNER')}\n"
                        f"│ ✅ {smallcaps('HOSTING ACCESS')}: {smallcaps('FULL')}\n"
                        f"│ 👑 {smallcaps('PERMISSIONS')}: {smallcaps('ALL')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            # Check in database
            owner = db.db.owners.find_one({"user_id": user_id})
            
            if not owner:
                # Check if in ADMIN_IDS but not in owners collection
                if user_id in config.ADMIN_IDS:
                    await update.message.reply_text(
                        format_text(
                            f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n"
                            f"     {heading('OWNER INFO')}\n"
                            f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n\n"
                            f"┌─────────────────────────┐\n"
                            f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                            f"│ 👑 {smallcaps('ROLE')}: {smallcaps('OWNER (Legacy)')}\n"
                            f"│ ✅ {smallcaps('STATUS')}: {smallcaps('ACTIVE')}\n"
                            f"└─────────────────────────┘\n\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                        )
                    )
                else:
                    await update.message.reply_text("❌ This user is not an owner!")
                return
            
            from database import make_aware
            added_at = owner.get('added_at')
            added_at_str = make_aware(added_at).strftime('%Y-%m-%d %H:%M:%S UTC') if added_at else 'Unknown'
            can_host = owner.get('can_host', False)
            added_by = owner.get('added_by_name', owner.get('added_by', 'Unknown'))
            
            status_icon = "✅ YES" if can_host else "❌ NO"
            
            message = format_text(
                f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n"
                f"     {heading('OWNER INFO')}\n"
                f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                f"│ 👤 {smallcaps('USERNAME')}: @{owner.get('username', 'N/A')}\n"
                f"│ 👑 {smallcaps('ROLE')}: {smallcaps('OWNER')}\n"
                f"│ 🔧 {smallcaps('HOSTING ACCESS')}: {smallcaps(status_icon)}\n"
                f"│ 🕐 {smallcaps('ADDED AT')}: {smallcaps(added_at_str)}\n"
                f"│ 👑 {smallcaps('ADDED BY')}: @{added_by}\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID!")
        except Exception as e:
            logger.error(f"Ownerinfo error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Register handlers
    application.add_handler(CommandHandler("addowner", addowner_command))
    application.add_handler(CommandHandler("removeowner", removeowner_command))
    application.add_handler(CommandHandler("ownerslist", ownerslist_command))
    application.add_handler(CommandHandler("ownerinfo", ownerinfo_command))