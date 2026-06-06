import asyncio
import uuid
import logging
from datetime import timedelta
from typing import Dict, Set
from telegram import Update
from telegram.ext import ContextTypes, CommandHandler

from utils.validators import validate_ip, validate_port, is_port_blocked, get_blocked_ports_list
from utils.fonts import heading, smallcaps, vip, format_text

logger = logging.getLogger(__name__)

# Global state
active_attacks: Dict[str, Dict] = {}
user_active_attacks: Dict[int, Set[str]] = {}

def get_user_active_attack_count(user_id: int) -> int:
    count = 0
    for attack_id, attack_info in active_attacks.items():
        if attack_info.get('user_id') == user_id:
            count += 1
    return count

def get_total_active_attacks() -> int:
    return len(active_attacks)

def format_attack_slots(current_attacks: int, max_attacks: int) -> str:
    slots = []
    for i in range(max_attacks):
        if i < current_attacks:
            slots.append("🔴 BUSY")
        else:
            slots.append("🟢 FREE")
    
    slot_display = ""
    for i, slot in enumerate(slots, 1):
        slot_display += f"   {smallcaps(f'Slot {i}')}: {smallcaps(slot)}\n"
    return slot_display

class AttackManager:
    def __init__(self, db, api_client, config):
        self.db = db
        self.api_client = api_client
        self.config = config
    
    async def check_attack_completion(self, context: ContextTypes.DEFAULT_TYPE):
        try:
            from database import get_current_time
            current_time = get_current_time()
            attacks_to_remove = []
            
            for attack_id, attack_info in active_attacks.items():
                ends_at = attack_info.get('ends_at')
                if ends_at and current_time >= ends_at:
                    user_id = attack_info.get('user_id')
                    chat_id = attack_info.get('chat_id')
                    message_id = attack_info.get('message_id')
                    target = attack_info.get('target')
                    port = attack_info.get('port')
                    duration = attack_info.get('duration')
                    attack_api_id = attack_info.get('attack_api_id')
                    concurrent = attack_info.get('concurrent', 1)
                    
                    remaining_attacks = get_user_active_attack_count(user_id) - 1
                    slot_display = format_attack_slots(remaining_attacks, self.config.MAX_CONCURRENT_ATTACKS_PER_USER)
                    total_active = get_total_active_attacks() - 1
                    
                    completion_message = format_text(
                        f"✨━━━━━━━━━━━━━━━━━━━━━━━✨\n"
                        f"     {heading('🎯 ATTACK COMPLETED 🎯')}\n"
                        f"✨━━━━━━━━━━━━━━━━━━━━━━━✨\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ ⚡ {smallcaps('TARGET')}: {target}:{port}\n"
                        f"│ ⏱️ {smallcaps('DURATION')}: {smallcaps(str(duration))}s\n"
                        f"│ 🔄 {smallcaps('CONCURRENT')}: {smallcaps(str(concurrent))}\n"
                        f"│ 🆔 {smallcaps('ID')}: {attack_api_id[:8] if attack_api_id else 'N/A'}...\n"
                        f"│ 🕐 {smallcaps('FINISHED')}: {smallcaps(current_time.strftime('%H:%M:%S UTC'))}\n"
                        f"└─────────────────────────┘\n\n"
                        f"📊 {smallcaps('STATUS')}: ✅ {smallcaps('COMPLETED SUCCESSFULLY')}\n\n"
                        f"🎮 {smallcaps('YOUR SLOTS')}:\n{slot_display}\n"
                        f"🌍 {smallcaps('GLOBAL ACTIVE')}: {total_active}/{self.config.MAX_TOTAL_CONCURRENT_ATTACKS}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"💡 {smallcaps('Use')} /attack {smallcaps('to start new attack')}\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                    
                    try:
                        if message_id:
                            try:
                                await context.bot.edit_message_text(
                                    chat_id=chat_id,
                                    message_id=message_id,
                                    text=completion_message
                                )
                            except Exception as e:
                                logger.error(f"Failed to edit message: {e}")
                                await context.bot.send_message(chat_id=chat_id, text=completion_message)
                        else:
                            await context.bot.send_message(chat_id=chat_id, text=completion_message)
                    except Exception as e:
                        logger.error(f"Failed to send completion message: {e}")
                    
                    attacks_to_remove.append(attack_id)
            
            for attack_id in attacks_to_remove:
                attack_info = active_attacks.get(attack_id)
                if attack_info:
                    user_id = attack_info.get('user_id')
                    if user_id in user_active_attacks:
                        user_active_attacks[user_id].discard(attack_id)
                        if len(user_active_attacks[user_id]) == 0:
                            del user_active_attacks[user_id]
                del active_attacks[attack_id]
        except Exception as e:
            logger.error(f"Error checking attack completion: {e}")
    
    async def attack_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        chat_id = update.effective_chat.id
        
        from database import get_current_time, make_aware
        
        # Check if user is blocked
        blocked = self.db.db.blocked_users.find_one({"user_id": user_id})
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
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            )
            return
        
        # Check personal use
        is_private_chat = update.effective_chat.type == 'private'
        can_use_personal = self.db.can_use_personal(user_id)
        
        if is_private_chat and not can_use_personal:
            await update.message.reply_text(
                format_text(
                    f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                    f"     {heading('PERSONAL USE BLOCKED')}\n"
                    f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ ❌ {smallcaps('Personal/Private use')}\n"
                    f"│    {smallcaps('of this bot is NOT')}\n"
                    f"│    {smallcaps('allowed!')}\n"
                    f"└─────────────────────────┘\n\n"
                    f"✅ {smallcaps('ALLOWED USAGE')}:\n"
                    f"├─• {smallcaps('Use bot in authorized groups only')}\n"
                    f"├─• {smallcaps('Contact admin for group access')}\n"
                    f"└─• {smallcaps('Contact admin for personal permission')}\n\n"
                    f"🆔 {smallcaps('Your ID')}: {user_id}\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            )
            return
        
        # Check group
        if update.effective_chat.type in ['group', 'supergroup']:
            if not self.db.is_group_allowed(chat_id):
                await update.message.reply_text(
                    format_text(
                        f"❌ {smallcaps('This group is NOT authorized to use the bot!')}\n\n"
                        f"{smallcaps('Please contact the administrator.')}"
                    )
                )
                return
        
        # Check if user is approved
        user = self.db.get_user(user_id)
        is_approved = user and user.get("approved", False) and (not user.get("expires_at") or make_aware(user.get("expires_at")) > get_current_time())
        
        # Parse arguments
        if len(context.args) != 3:
            blocked_ports_str = get_blocked_ports_list()
            
            # Trial info for non-approved users
            trial_info = ""
            if not is_approved:
                trial_attacks_used = self.db.get_user_trial_attacks_used(user_id)
                trial_completed = self.db.is_trial_completed(user_id)
                remaining = self.config.TRIAL_ATTACKS_LIMIT - trial_attacks_used
                if not trial_completed and remaining > 0:
                    trial_info = f"\n🎟️ {smallcaps('TRIAL MODE')}: {remaining} {smallcaps('free attacks remaining')}"
            
            await update.message.reply_text(
                format_text(
                    f"❌ {smallcaps('Usage')}: /attack ip port duration\n\n"
                    f"{smallcaps('Example')}: /attack 192.168.1.1 80 60\n\n"
                    f"{smallcaps('Parameters')}:\n"
                    f"• {smallcaps('ip')} - {smallcaps('Target IP address')}\n"
                    f"• {smallcaps('port')} - {smallcaps('Port number (1-65535)')}\n"
                    f"• {smallcaps('duration')} - {smallcaps('Seconds')} ({self.config.MIN_ATTACK_DURATION}-{self.config.MAX_ATTACK_DURATION}){trial_info}\n\n"
                    f"🚫 {smallcaps('Blocked Ports')}: {blocked_ports_str}"
                )
            )
            return
        
        ip = context.args[0]
        port_str = context.args[1]
        duration_str = context.args[2]
        
        # Validate
        if not validate_ip(ip):
            await update.message.reply_text("❌ Invalid IP address format.")
            return
        
        try:
            port = int(port_str)
            if not validate_port(port):
                await update.message.reply_text(f"❌ Invalid port. Must be between 1 and 65535.")
                return
            if is_port_blocked(port):
                await update.message.reply_text(
                    format_text(
                        f"❌ {smallcaps(f'Port {port} is blocked!')}\n\n"
                        f"🚫 {smallcaps('Blocked ports')}: {get_blocked_ports_list()}"
                    )
                )
                return
        except ValueError:
            await update.message.reply_text("❌ Invalid port.")
            return
        
        try:
            duration = int(duration_str)
            if duration < self.config.MIN_ATTACK_DURATION:
                await update.message.reply_text(f"❌ Invalid duration. Minimum is {self.config.MIN_ATTACK_DURATION} seconds.")
                return
            if duration > self.config.MAX_ATTACK_DURATION:
                original_duration = duration
                duration = self.config.MAX_ATTACK_DURATION
                await update.message.reply_text(f"⚠️ Duration {original_duration}s exceeds maximum limit of {self.config.MAX_ATTACK_DURATION}s! Auto-adjusted to {self.config.MAX_ATTACK_DURATION}s.")
        except ValueError:
            await update.message.reply_text("❌ Invalid duration.")
            return
        
        # Check limits for approved users
        if is_approved:
            user_active_count = get_user_active_attack_count(user_id)
            
            if user_active_count >= self.config.MAX_CONCURRENT_ATTACKS_PER_USER:
                slot_display = format_attack_slots(user_active_count, self.config.MAX_CONCURRENT_ATTACKS_PER_USER)
                await update.message.reply_text(
                    format_text(
                        f"⏳━━━━━━━━━━━━━━━━━━━━━━━⏳\n"
                        f"     {heading('ATTACK LIMIT REACHED')}\n"
                        f"⏳━━━━━━━━━━━━━━━━━━━━━━━⏳\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ ⚠️ {smallcaps('You have reached your')}\n"
                        f"│    {smallcaps('concurrent attack limit!')}\n"
                        f"│\n"
                        f"│ 📊 {smallcaps('YOUR ACTIVE')}: {user_active_count}/{self.config.MAX_CONCURRENT_ATTACKS_PER_USER}\n"
                        f"└─────────────────────────┘\n\n"
                        f"🎮 {smallcaps('YOUR SLOTS')}:\n{slot_display}\n\n"
                        f"💡 {smallcaps('Please wait for some attacks')}\n"
                        f"   {smallcaps('to finish before starting new ones.')}\n\n"
                        f"📊 {smallcaps('Use')} /myattacks {smallcaps('to check status')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            total_active = get_total_active_attacks()
            if total_active >= self.config.MAX_TOTAL_CONCURRENT_ATTACKS:
                await update.message.reply_text(
                    format_text(
                        f"🌍━━━━━━━━━━━━━━━━━━━━━━━🌍\n"
                        f"     {heading('SYSTEM AT CAPACITY')}\n"
                        f"🌍━━━━━━━━━━━━━━━━━━━━━━━🌍\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ ⚠️ {smallcaps('Server is at maximum')}\n"
                        f"│    {smallcaps('attack capacity!')}\n"
                        f"│\n"
                        f"│ 📊 {smallcaps('TOTAL ACTIVE')}: {total_active}/{self.config.MAX_TOTAL_CONCURRENT_ATTACKS}\n"
                        f"└─────────────────────────┘\n\n"
                        f"💡 {smallcaps('Please try again in a few moments.')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
        
        # Check trial limits
        trial_attacks_limit = self.config.TRIAL_ATTACKS_LIMIT
        trial_attacks_used = self.db.get_user_trial_attacks_used(user_id)
        trial_completed = self.db.is_trial_completed(user_id)
        remaining_trial = trial_attacks_limit - trial_attacks_used
        
        if not is_approved and trial_completed:
            await update.message.reply_text(
                format_text(
                    f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                    f"     {heading('TRIAL COMPLETED')}\n"
                    f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ ⚠️ {smallcaps('Your free trial has')}\n"
                    f"│    {smallcaps('been completed!')}\n"
                    f"│\n"
                    f"│ ✅ {smallcaps('You used')}: {trial_attacks_used}/{trial_attacks_limit} {smallcaps('free attacks')}\n"
                    f"└─────────────────────────┘\n\n"
                    f"💡 {smallcaps('TO CONTINUE USING')}:\n"
                    f"├─• {smallcaps('Purchase a plan using')} /price\n"
                    f"├─• {smallcaps('Redeem a key with')} /redeem\n"
                    f"└─• {smallcaps('Contact administrator')}\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            )
            return
        
        if not is_approved and remaining_trial <= 0 and not trial_completed:
            self.db.set_trial_completed(user_id)
            await update.message.reply_text(
                format_text(
                    f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                    f"     {heading('TRIAL COMPLETED')}\n"
                    f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ ⚠️ {smallcaps(f'Your {trial_attacks_limit} free')}\n"
                    f"│    {smallcaps('attacks are now over!')}\n"
                    f"└─────────────────────────┘\n\n"
                    f"💡 {smallcaps('TO CONTINUE USING')}:\n"
                    f"├─• {smallcaps('Purchase a plan using')} /price\n"
                    f"├─• {smallcaps('Redeem a key with')} /redeem\n"
                    f"└─• {smallcaps('Contact administrator')}\n\n"
                    f"💎 {smallcaps('PRICING PLANS')}:\n"
                    f"├─• 1 DAY - {vip('200rs')}\n"
                    f"├─• 7 DAYS - {vip('800rs')}\n"
                    f"└─• 30 DAYS - {vip('2000rs')}\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            )
            return
        
        # Determine concurrent value
        concurrent = 1
        if user_id in self.config.ADMIN_IDS:
            concurrent = 3
        elif self.db.is_reseller(user_id):
            concurrent = 2
        
        # Status suffix for trial
        status_suffix = ""
        if not is_approved and not trial_completed and remaining_trial > 0:
            status_suffix = f"\n🎟️ {smallcaps('TRIAL')}: {remaining_trial - 1} {smallcaps('attacks left')}"
        
        # Launch attack - Beautiful UI
        status_msg = await update.message.reply_text(
            format_text(
                f"🎯━━━━━━━━━━━━━━━━━━━━━━━🎯\n"
                f"     {heading('🚀 LAUNCHING ATTACK 🚀')}\n"
                f"🎯━━━━━━━━━━━━━━━━━━━━━━━🎯\n\n"
                f"┌─────────────────────────┐\n"
                f"│ ⚡ {smallcaps('TARGET')}: {ip}:{port}\n"
                f"│ ⏱️ {smallcaps('DURATION')}: {smallcaps(str(duration))}s\n"
                f"│ 🔄 {smallcaps('CONCURRENT')}: {smallcaps(str(concurrent))}\n"
                f"│ 🕐 {smallcaps('STARTED')}: {smallcaps(get_current_time().strftime('%H:%M:%S UTC'))}\n"
                f"└─────────────────────────┘\n\n"
                f"🔄 {smallcaps('Attack in progress...')}{status_suffix}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━"
            )
        )
        
        response = self.api_client.launch_attack(ip, port, duration, concurrent)
        
        if response.get("success"):
            attack_id = response.get("attack_id", str(uuid.uuid4()))
            ends_at = get_current_time() + timedelta(seconds=duration)
            
            # Log to database
            log_id = self.db.log_attack(user_id, ip, port, duration, "success", str(response))
            if log_id:
                self.db.update_attack_id(log_id, attack_id)
            
            # Increment trial counter for non-approved users
            if not is_approved:
                new_trial_count = self.db.increment_trial_attacks_used(user_id)
                remaining_after = trial_attacks_limit - new_trial_count
                
                if remaining_after <= 0:
                    self.db.set_trial_completed(user_id)
                
                if remaining_after <= 0:
                    message = format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('✅ ATTACK COMPLETED ✅')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 🎯 {smallcaps('TARGET')}: {ip}:{port}\n"
                        f"│ ⏱️ {smallcaps('DURATION')}: {smallcaps(str(duration))}s\n"
                        f"│ 🎟️ {smallcaps('ATTACKS USED')}: {new_trial_count}/{trial_attacks_limit}\n"
                        f"└─────────────────────────┘\n\n"
                        f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                        f"     {heading('TRIAL COMPLETED')}\n"
                        f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                        f"⚠️ {smallcaps(f'Your {trial_attacks_limit} free attacks are now over!')}\n\n"
                        f"💎 {smallcaps('TO CONTINUE USING')}:\n"
                        f"├─• /price - {smallcaps('View pricing plans')}\n"
                        f"├─• /redeem [key] - {smallcaps('If you have a key')}\n"
                        f"└─• {smallcaps('Contact administrator')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                else:
                    message = format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('✅ ATTACK LAUNCHED ✅')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 🎯 {smallcaps('TARGET')}: {ip}:{port}\n"
                        f"│ ⏱️ {smallcaps('DURATION')}: {smallcaps(str(duration))}s\n"
                        f"│ 🎟️ {smallcaps('REMAINING TRIAL')}: {remaining_after}/{trial_attacks_limit}\n"
                        f"└─────────────────────────┘\n\n"
                        f"🎟️ {smallcaps(f'You have {remaining_after} free attacks left!')}\n\n"
                        f"💡 {smallcaps('To get more attacks')}:\n"
                        f"├─• /price - {smallcaps('View pricing plans')}\n"
                        f"├─• /redeem [key] - {smallcaps('Use a paid key')}\n"
                        f"└─• {smallcaps('Contact administrator')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                await status_msg.edit_text(message)
            else:
                # Store in active attacks for paid users
                unique_attack_id = str(uuid.uuid4())
                active_attacks[unique_attack_id] = {
                    'user_id': user_id, 'chat_id': chat_id, 'message_id': status_msg.message_id,
                    'target': ip, 'port': port, 'duration': duration, 'ends_at': ends_at,
                    'attack_api_id': attack_id, 'concurrent': concurrent
                }
                
                if user_id not in user_active_attacks:
                    user_active_attacks[user_id] = set()
                user_active_attacks[user_id].add(unique_attack_id)
                
                new_user_active = get_user_active_attack_count(user_id)
                new_total_active = get_total_active_attacks()
                slot_display = format_attack_slots(new_user_active, self.config.MAX_CONCURRENT_ATTACKS_PER_USER)
                
                message = format_text(
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     {heading('✅ ATTACK LAUNCHED ✅')}\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🎯 {smallcaps('TARGET')}: {ip}:{port}\n"
                    f"│ ⏱️ {smallcaps('DURATION')}: {smallcaps(str(duration))}s\n"
                    f"│ 🔄 {smallcaps('CONCURRENT')}: {smallcaps(str(concurrent))}\n"
                    f"│ 🆔 {smallcaps('ID')}: {attack_id[:8] if attack_id else 'N/A'}...\n"
                    f"│ ⏰ {smallcaps('ENDS AT')}: {smallcaps(ends_at.strftime('%H:%M:%S UTC'))}\n"
                    f"└─────────────────────────┘\n\n"
                    f"🎮 {smallcaps('YOUR SLOTS')}:\n{slot_display}\n"
                    f"📊 {smallcaps('GLOBAL STATUS')}:\n"
                    f"├─ {smallcaps('YOUR ACTIVE')}: {new_user_active}/{self.config.MAX_CONCURRENT_ATTACKS_PER_USER}\n"
                    f"├─ {smallcaps('TOTAL ACTIVE')}: {new_total_active}/{self.config.MAX_TOTAL_CONCURRENT_ATTACKS}\n"
                    f"└─ {smallcaps('REMAINING SLOTS')}: {self.config.MAX_TOTAL_CONCURRENT_ATTACKS - new_total_active}\n\n"
                    f"⚠️ {smallcaps(f'You can launch up to {self.config.MAX_CONCURRENT_ATTACKS_PER_USER - new_user_active} more attacks!')}\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"💡 {smallcaps('Use')} /myattacks {smallcaps('to check all your attacks!')}\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
                await status_msg.edit_text(message)
        else:
            error_msg = response.get("error", "Unknown error")
            self.db.log_attack(user_id, ip, port, duration, "failed", str(response))
            
            message = format_text(
                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                f"     {heading('❌ ATTACK FAILED ❌')}\n"
                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🎯 {smallcaps('TARGET')}: {ip}:{port}\n"
                f"│ ⏱️ {smallcaps('DURATION')}: {smallcaps(str(duration))}s\n"
                f"│ ⚠️ {smallcaps('ERROR')}: {smallcaps(error_msg)}\n"
                f"└─────────────────────────┘\n\n"
                f"🔍 {smallcaps('POSSIBLE REASONS')}:\n"
                f"├─• {smallcaps('Invalid parameters')}\n"
                f"├─• {smallcaps('Port is blocked')}\n"
                f"├─• {smallcaps('Rate limit exceeded')}\n"
                f"├─• {smallcaps('API server not running')}\n"
                f"└─• {smallcaps('Service unavailable')}\n\n"
                f"💡 {smallcaps(f'Make sure the API server is running at: {self.api_client.api_url}')}\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            await status_msg.edit_text(message)
    
    async def myattacks_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        
        # Check if user is blocked
        blocked = self.db.db.blocked_users.find_one({"user_id": user_id})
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
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            )
            return
        
        # Check if user is approved
        from database import get_current_time, make_aware
        user = self.db.get_user(user_id)
        is_approved = user and user.get("approved", False) and (not user.get("expires_at") or make_aware(user.get("expires_at")) > get_current_time())
        
        if not is_approved:
            await update.message.reply_text("❌ You are not approved to use this bot.")
            return
        
        active_count = get_user_active_attack_count(user_id)
        slot_display = format_attack_slots(active_count, self.config.MAX_CONCURRENT_ATTACKS_PER_USER)
        total_active = get_total_active_attacks()
        
        if user_id in user_active_attacks and len(user_active_attacks[user_id]) > 0:
            message = format_text(
                f"🎯━━━━━━━━━━━━━━━━━━━━━━━🎯\n"
                f"     {heading('YOUR ACTIVE ATTACKS')}\n"
                f"🎯━━━━━━━━━━━━━━━━━━━━━━━🎯\n\n"
                f"📊 {smallcaps('YOUR SLOTS')}:\n{slot_display}\n"
                f"🌍 {smallcaps('GLOBAL')}: {total_active}/{self.config.MAX_TOTAL_CONCURRENT_ATTACKS}\n\n"
            )
            
            attack_num = 1
            for attack_id in list(user_active_attacks[user_id]):
                attack_info = active_attacks.get(attack_id, {})
                if attack_info:
                    target = attack_info.get('target', 'Unknown')
                    port = attack_info.get('port', 'Unknown')
                    duration = attack_info.get('duration', 0)
                    concurrent = attack_info.get('concurrent', 1)
                    ends_at = attack_info.get('ends_at')
                    
                    if ends_at:
                        remaining = int((ends_at - get_current_time()).total_seconds())
                        if remaining < 0:
                            remaining = 0
                    else:
                        remaining = 0
                    
                    message += (
                        f"┌─── {smallcaps(f'ATTACK #{attack_num}')} ───┐\n"
                        f"│ 🔹 {smallcaps('TARGET')}: {target}:{port}\n"
                        f"│ 🔄 {smallcaps('CONCURRENT')}: {smallcaps(str(concurrent))}\n"
                        f"│ ⏱️ {smallcaps('TIME LEFT')}: {smallcaps(str(remaining))}s\n"
                        f"│ ⏱️ {smallcaps('DURATION')}: {smallcaps(str(duration))}s\n"
                        f"└─────────────────────────┘\n\n"
                    )
                    attack_num += 1
            
            remaining_slots = self.config.MAX_CONCURRENT_ATTACKS_PER_USER - active_count
            if remaining_slots > 0:
                message += f"💡 {smallcaps(f'You can launch {remaining_slots} more attack(s)!')}\n"
                message += f"   {smallcaps('Use')} /attack {smallcaps('to start new attacks!')}\n"
            
            message += (
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
        else:
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('NO ACTIVE ATTACKS')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"🎮 {smallcaps('YOUR SLOTS')}:\n{slot_display}\n"
                f"🌍 {smallcaps('GLOBAL')}: {total_active}/{self.config.MAX_TOTAL_CONCURRENT_ATTACKS}\n\n"
                f"💡 {smallcaps('Use')} /attack {smallcaps('to start attacks!')}\n"
                f"   {smallcaps(f'You can run up to {self.config.MAX_CONCURRENT_ATTACKS_PER_USER} at once!')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
        
        await update.message.reply_text(message)

def register_attack_handlers(application, attack_manager):
    application.add_handler(CommandHandler("attack", attack_manager.attack_command))
    application.add_handler(CommandHandler("myattacks", attack_manager.myattacks_command))