from .admin import register_admin_handlers
from .user import register_user_handlers
from .reseller import register_reseller_handlers
from .trial import register_trial_handlers
from .hosting import register_hosting_handlers
from .broadcast import register_broadcast_handlers
from .attack import register_attack_handlers, AttackManager, active_attacks, user_active_attacks, get_user_active_attack_count, get_total_active_attacks, format_attack_slots
from .referral import register_referral_handlers
from .owner import register_owner_handlers
from .blockusers import register_blockuser_handlers

from utils.api_client import APIClient
from config import API_URL, API_KEY, MAX_ATTACK_DURATION

# Create api_client instance to be used across modules
api_client = APIClient(API_URL, API_KEY, MAX_ATTACK_DURATION)

__all__ = [
    'register_admin_handlers',
    'register_user_handlers',
    'register_reseller_handlers',
    'register_trial_handlers',
    'register_hosting_handlers',
    'register_broadcast_handlers',
    'register_attack_handlers',
    'register_referral_handlers',
    'register_owner_handlers',
    'register_blockuser_handlers',
    'AttackManager',
    'active_attacks',
    'user_active_attacks',
    'get_user_active_attack_count',
    'get_total_active_attacks',
    'format_attack_slots',
    'api_client'
]