# utils.py
from database import db
import os
import re
from dotenv import load_dotenv

load_dotenv()

def is_owner(user_id):
    """Check if user is an owner (including main owner)"""
    try:
        main_owner_str = os.getenv('MAIN_OWNER_ID')
        if not main_owner_str:
            print("⚠️ Warning: MAIN_OWNER_ID not set in .env file")
            return db.is_owner(user_id)
        
        main_owner = int(main_owner_str)
        return user_id == main_owner or db.is_owner(user_id)
    except (ValueError, TypeError) as e:
        print(f"⚠️ Error checking owner: {e}")
        return db.is_owner(user_id)
    except Exception as e:
        print(f"⚠️ Unexpected error in is_owner: {e}")
        return False

def is_main_owner(user_id):
    """Check if user is the main owner"""
    try:
        main_owner_str = os.getenv('MAIN_OWNER_ID')
        if not main_owner_str:
            print("⚠️ Warning: MAIN_OWNER_ID not set in .env file")
            return False
        
        main_owner = int(main_owner_str)
        return user_id == main_owner
    except (ValueError, TypeError) as e:
        print(f"⚠️ Error checking main owner: {e}")
        return False
    except Exception as e:
        print(f"⚠️ Unexpected error in is_main_owner: {e}")
        return False

def is_reseller(user_id):
    """Check if user is a reseller"""
    try:
        return db.is_reseller(user_id)
    except Exception as e:
        print(f"⚠️ Error checking reseller: {e}")
        return False

def is_authorized(user_id):
    """Check if user is either owner or reseller"""
    try:
        return is_owner(user_id) or is_reseller(user_id)
    except Exception as e:
        print(f"⚠️ Error checking authorization: {e}")
        return False

def format_stock_message(stock_items):
    """Format stock message for display - No markdown, plain text for keys"""
    try:
        if not stock_items:
            return "📦 No keys in stock!"
        
        # Group by validity
        grouped = {}
        for key in stock_items:
            try:
                validity_value = key.get('validity_value', 0)
                validity_type = key.get('validity_type', 'day')
                price = key.get('price', 0)
                
                validity = f"{validity_value}{validity_type}"
                if validity not in grouped:
                    grouped[validity] = {'count': 0, 'price': price}
                grouped[validity]['count'] += 1
                if grouped[validity]['price'] != price:
                    grouped[validity]['price'] = price
            except Exception as e:
                print(f"⚠️ Error processing key: {e}")
                continue
        
        if not grouped:
            return "📦 No valid keys in stock!"
        
        # Plain text for keys - NO font styling
        text = "📦 KEYS IN STOCK 📦\n\n"
        for validity, data in sorted(grouped.items()):
            text += f"• {validity}: {data['count']} keys (₹{data['price']} each)\n"
        
        text += f"\n📊 Total Keys: {len(stock_items)}"
        return text
        
    except Exception as e:
        print(f"⚠️ Error formatting stock message: {e}")
        return "📦 Error loading stock information!"

def format_price(amount):
    """Format price in Indian Rupees"""
    try:
        return f"₹{amount:,}"
    except:
        return f"₹{amount}"

def format_date(date_obj):
    """Format datetime object to string"""
    try:
        if date_obj:
            return date_obj.strftime('%Y-%m-%d %H:%M:%S')
        return "Not set"
    except:
        return "Invalid date"

def validate_user_id(user_id_str):
    """Validate and convert user ID to integer"""
    try:
        user_id = int(user_id_str)
        if user_id <= 0:
            return None, "User ID must be positive"
        return user_id, None
    except ValueError:
        return None, "Invalid user ID format"
    except Exception as e:
        return None, f"Error: {str(e)}"

def validate_amount(amount_str):
    """Validate and convert amount to integer"""
    try:
        amount = int(amount_str)
        if amount <= 0:
            return None, "Amount must be positive"
        return amount, None
    except ValueError:
        return None, "Invalid amount format"
    except Exception as e:
        return None, f"Error: {str(e)}"

def validate_days(days_str):
    """Validate and convert days to integer"""
    try:
        days = int(days_str)
        if days <= 0:
            return None, "Days must be positive"
        if days > 365:
            return None, "Days cannot exceed 365"
        return days, None
    except ValueError:
        return None, "Invalid days format"
    except Exception as e:
        return None, f"Error: {str(e)}"

def validate_key_type(validity_type, validity_value):
    """Validate key type and value"""
    valid_days = [1,2,3,4,5,6,7,8,9,10,15,20,30,60]
    valid_hours = [5,12]
    
    if validity_type == 'day':
        if validity_value not in valid_days:
            return False, f"Invalid days! Allowed: {', '.join(map(str, valid_days))}"
    elif validity_type == 'hour':
        if validity_value not in valid_hours:
            return False, f"Invalid hours! Allowed: {', '.join(map(str, valid_hours))}"
    else:
        return False, "Invalid type! Use 'day' or 'hour'"
    
    return True, "Valid"

def get_user_info(bot, user_id):
    """Get user information safely"""
    try:
        user = bot.get_chat(user_id)
        return {
            'id': user.id,
            'username': user.username,
            'first_name': user.first_name,
            'last_name': user.last_name
        }
    except Exception as e:
        print(f"⚠️ Error getting user info for {user_id}: {e}")
        return {
            'id': user_id,
            'username': None,
            'first_name': str(user_id),
            'last_name': None
        }

def get_valid_days():
    """Get list of valid day values"""
    return [1,2,3,4,5,6,7,8,9,10,15,20,30,60]

def get_valid_hours():
    """Get list of valid hour values"""
    return [5,12]

def is_valid_key_type(validity_type, validity_value):
    """Check if key type is valid"""
    if validity_type == 'day':
        return validity_value in get_valid_days()
    elif validity_type == 'hour':
        return validity_value in get_valid_hours()
    return False

def get_stock_summary(stock_items):
    """Get stock summary grouped by type"""
    try:
        if not stock_items:
            return "📦 No keys in stock"
        
        summary = {}
        for key in stock_items:
            key_type = f"{key.get('validity_value', 0)}{key.get('validity_type', 'day')}"
            if key_type not in summary:
                summary[key_type] = {
                    'count': 0,
                    'price': key.get('price', 0)
                }
            summary[key_type]['count'] += 1
        
        text = "📊 Stock Summary:\n"
        for key_type, data in sorted(summary.items()):
            text += f"• {key_type}: {data['count']} keys (₹{data['price']} each)\n"
        
        return text
    except Exception as e:
        return f"Error getting stock summary: {e}"

# ============ FONT FORMATTER ============

class FontFormatter:
    """Global font formatter for all bot messages"""
    
    # Mathematical Bold (Heading ke liye)
    BOLD_MAP = {
        'A': '𝐀', 'B': '𝐁', 'C': '𝐂', 'D': '𝐃', 'E': '𝐄', 'F': '𝐅', 'G': '𝐆',
        'H': '𝐇', 'I': '𝐈', 'J': '𝐉', 'K': '𝐊', 'L': '𝐋', 'M': '𝐌', 'N': '𝐍',
        'O': '𝐎', 'P': '𝐏', 'Q': '𝐐', 'R': '𝐑', 'S': '𝐒', 'T': '𝐓', 'U': '𝐔',
        'V': '𝐕', 'W': '𝐖', 'X': '𝐗', 'Y': '𝐘', 'Z': '𝐙',
        'a': '𝐚', 'b': '𝐛', 'c': '𝐜', 'd': '𝐝', 'e': '𝐞', 'f': '𝐟', 'g': '𝐠',
        'h': '𝐡', 'i': '𝐢', 'j': '𝐣', 'k': '𝐤', 'l': '𝐥', 'm': '𝐦', 'n': '𝐧',
        'o': '𝐨', 'p': '𝐩', 'q': '𝐪', 'r': '𝐫', 's': '𝐬', 't': '𝐭', 'u': '𝐮',
        'v': '𝐯', 'w': '𝐰', 'x': '𝐱', 'y': '𝐲', 'z': '𝐳'
    }
    
    # Small Caps (Normal text ke liye)
    SMALL_CAPS_MAP = {
        'a': 'ᴀ', 'b': 'ʙ', 'c': 'ᴄ', 'd': 'ᴅ', 'e': 'ᴇ', 'f': 'ꜰ', 'g': 'ɢ',
        'h': 'ʜ', 'i': 'ɪ', 'j': 'ᴊ', 'k': 'ᴋ', 'l': 'ʟ', 'm': 'ᴍ', 'n': 'ɴ',
        'o': 'ᴏ', 'p': 'ᴘ', 'q': 'ǫ', 'r': 'ʀ', 's': 'ꜱ', 't': 'ᴛ', 'u': 'ᴜ',
        'v': 'ᴠ', 'w': 'ᴡ', 'x': 'x', 'y': 'ʏ', 'z': 'ᴢ',
        'A': 'ᴀ', 'B': 'ʙ', 'C': 'ᴄ', 'D': 'ᴅ', 'E': 'ᴇ', 'F': 'ꜰ', 'G': 'ɢ',
        'H': 'ʜ', 'I': 'ɪ', 'J': 'ᴊ', 'K': 'ᴋ', 'L': 'ʟ', 'M': 'ᴍ', 'N': 'ɴ',
        'O': 'ᴏ', 'P': 'ᴘ', 'Q': 'ǫ', 'R': 'ʀ', 'S': 'ꜱ', 'T': 'ᴛ', 'U': 'ᴜ',
        'V': 'ᴠ', 'W': 'ᴡ', 'X': 'x', 'Y': 'ʏ', 'Z': 'ᴢ'
    }
    
    # Alternative Small Caps
    ALT_SMALL_CAPS_MAP = {
        'a': 'ᴀ', 'b': 'ʙ', 'c': 'ᴄ', 'd': 'ᴅ', 'e': 'ᴇ', 'f': 'ꜰ', 'g': 'ɢ',
        'h': 'ʜ', 'i': 'ɪ', 'j': 'ᴊ', 'k': 'ᴋ', 'l': 'ʟ', 'm': 'ᴍ', 'n': 'ɴ',
        'o': 'ᴏ', 'p': 'ᴘ', 'q': 'ǫ', 'r': 'ʀ', 's': 'ꜱ', 't': 'ᴛ', 'u': 'ᴜ',
        'v': 'ᴠ', 'w': 'ᴡ', 'x': 'x', 'y': 'ʏ', 'z': 'ᴢ',
        'A': 'ᴀ', 'B': 'ʙ', 'C': 'ᴄ', 'D': 'ᴅ', 'E': 'ᴇ', 'F': 'ꜰ', 'G': 'ɢ',
        'H': 'ʜ', 'I': 'ɪ', 'J': 'ᴊ', 'K': 'ᴋ', 'L': 'ʟ', 'M': 'ᴍ', 'N': 'ɴ',
        'O': 'ᴏ', 'P': 'ᴘ', 'Q': 'ǫ', 'R': 'ʀ', 'S': 'ꜱ', 'T': 'ᴛ', 'U': 'ᴜ',
        'V': 'ᴠ', 'W': 'ᴡ', 'X': 'x', 'Y': 'ʏ', 'Z': 'ᴢ'
    }
    
    # Keys that should be excluded from font styling
    KEY_PATTERNS = [
        r'^[A-Z0-9]{8,}$',  # 8+ character alphanumeric keys
        r'^KEY[0-9]+$',      # KEY123 format
        r'^[A-Z0-9]{4,}-[A-Z0-9]{4,}-[A-Z0-9]{4,}$',  # KEY-KEY-KEY format
        r'^[a-f0-9]{32}$',   # MD5 format
        r'^[A-Z0-9]{16}$',   # 16 char keys
    ]
    
    def text(self, message: str, style: str = "auto") -> str:
        """
        Apply font styling to text - commands automatically protected
        Keys and important data are excluded from styling
        """
        if style == "none":
            return message
        
        # Check if message contains a key pattern
        if self._contains_key(message):
            return message  # Return as-is without styling
        
        if style == "bold":
            return self._apply_bold(message)
        elif style == "smallcaps":
            return self._apply_smallcaps(message)
        elif style == "altcaps":
            return self._apply_altcaps(message)
        else:  # auto
            return self._apply_auto_style(message)
    
    def _contains_key(self, text: str) -> bool:
        """Check if text contains a key pattern that should not be styled"""
        import re
        for pattern in self.KEY_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        
        # Also check for common key prefixes
        key_prefixes = ['key:', 'key-', 'apk_', '.apk', 'https://', 'http://']
        text_lower = text.lower()
        for prefix in key_prefixes:
            if prefix in text_lower:
                return True
        
        return False
    
    def _apply_bold(self, text: str) -> str:
        """Apply bold but protect commands and keys"""
        result = []
        i = 0
        while i < len(text):
            if text[i] == '/' and i + 1 < len(text):
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == '/' or text[j] == '_' or text[j] == '@'):
                    j += 1
                result.append(text[i:j])
                i = j
            else:
                # Check if this part contains a key pattern
                remaining = text[i:min(i+50, len(text))]
                if self._contains_key(remaining):
                    # Skip styling for key content
                    result.append(remaining)
                    break
                else:
                    char = text[i]
                    if char in self.BOLD_MAP:
                        result.append(self.BOLD_MAP[char])
                    else:
                        result.append(char)
                    i += 1
        return ''.join(result)
    
    def _apply_smallcaps(self, text: str) -> str:
        """Apply smallcaps but protect commands and keys"""
        result = []
        i = 0
        while i < len(text):
            if text[i] == '/' and i + 1 < len(text):
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == '/' or text[j] == '_' or text[j] == '@'):
                    j += 1
                result.append(text[i:j])
                i = j
            else:
                # Check if this part contains a key pattern
                remaining = text[i:min(i+50, len(text))]
                if self._contains_key(remaining):
                    result.append(remaining)
                    break
                else:
                    char = text[i]
                    if char in self.SMALL_CAPS_MAP:
                        result.append(self.SMALL_CAPS_MAP[char])
                    else:
                        result.append(char)
                    i += 1
        return ''.join(result)
    
    def _apply_altcaps(self, text: str) -> str:
        """Apply alt smallcaps but protect commands and keys"""
        result = []
        i = 0
        while i < len(text):
            if text[i] == '/' and i + 1 < len(text):
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == '/' or text[j] == '_' or text[j] == '@'):
                    j += 1
                result.append(text[i:j])
                i = j
            else:
                # Check if this part contains a key pattern
                remaining = text[i:min(i+50, len(text))]
                if self._contains_key(remaining):
                    result.append(remaining)
                    break
                else:
                    char = text[i]
                    if char in self.ALT_SMALL_CAPS_MAP:
                        result.append(self.ALT_SMALL_CAPS_MAP[char])
                    else:
                        result.append(char)
                    i += 1
        return ''.join(result)
    
    def _apply_auto_style(self, text: str) -> str:
        """Auto style with command protection and key protection"""
        lines = text.split('\n')
        styled_lines = []
        
        for line in lines:
            # Check if line contains a key
            if self._contains_key(line):
                styled_lines.append(line)  # No styling for key lines
            # Check if line is a heading (has emojis or dashes)
            elif any(emoji in line for emoji in ['✅', '❌', '📋', '💰', '🎟️', '🤖', '🚫', '📊', '🔄', '👑', '📦', '🎮', '📱', '🔄', '⚠️']) or '━━' in line:
                styled_lines.append(self._style_heading(line))
            else:
                styled_lines.append(self._apply_smallcaps(line))
        
        return '\n'.join(styled_lines)
    
    def _style_heading(self, line: str) -> str:
        """Style heading line"""
        parts = re.split(r'([✅❌📋💰🎟️🤖🚫📊🔄👑📦🎮📱🔄⚠️━━━]+)', line)
        styled_parts = []
        
        for part in parts:
            if part and not any(e in part for e in ['✅', '❌', '📋', '💰', '🎟️', '🤖', '🚫', '📊', '🔄', '👑', '📦', '🎮', '📱', '⚠️', '━']):
                if part.strip() and not self._contains_key(part):
                    styled_parts.append(self._apply_bold(part))
                else:
                    styled_parts.append(part)
            else:
                styled_parts.append(part)
        
        return ''.join(styled_parts)
    
    def bold(self, text: str) -> str:
        return self._apply_bold(text)
    
    def smallcaps(self, text: str) -> str:
        return self._apply_smallcaps(text)
    
    def alt_smallcaps(self, text: str) -> str:
        return self._apply_altcaps(text)
    
    def heading(self, text: str) -> str:
        return self.bold(text)
    
    def vip(self, text: str) -> str:
        return self.alt_smallcaps(text)
    
    def format_key(self, key: str) -> str:
        """Format key without any font styling - PURE TEXT"""
        return key


# Global instance
font_formatter = FontFormatter()

def format_text(text: str, style: str = "auto") -> str:
    """Quick function to format text - commands and keys automatically protected"""
    # If text looks like a key, return as-is
    if font_formatter._contains_key(text):
        return text
    return font_formatter.text(text, style)

# Alias functions for convenience
def heading(text: str) -> str:
    return font_formatter.heading(text)

def smallcaps(text: str) -> str:
    return font_formatter.smallcaps(text)

def altcaps(text: str) -> str:
    return font_formatter.alt_smallcaps(text)

def vip(text: str) -> str:
    return font_formatter.vip(text)

def bold(text: str) -> str:
    return font_formatter.bold(text)

def format_key(key: str) -> str:
    """Format key - NO FONT STYLING, pure text for redemption"""
    return key

print("✅ Utils module loaded successfully with key protection!")