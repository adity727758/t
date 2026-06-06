# utils/fonts.py
import re
import logging

logger = logging.getLogger(__name__)

class FontFormatter:
    """Global font formatter for all bot messages"""
    
    # Mathematical Bold (Heading ke liye - 𝐇𝐞𝐥𝐥𝐨 style)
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
    
    # Small Caps (Normal text ke liye - ʙᴏᴛ ᴍᴀsᴛᴇʀ style)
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
    
    # Alternative Small Caps (ᴄʏʙᴇʀ ᴋɪɴɢ style)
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
    
    # Bubble text (optional)
    BUBBLE_MAP = {
        'a': 'ⓐ', 'b': 'ⓑ', 'c': 'ⓒ', 'd': 'ⓓ', 'e': 'ⓔ', 'f': 'ⓕ', 'g': 'ⓖ',
        'h': 'ⓗ', 'i': 'ⓘ', 'j': 'ⓙ', 'k': 'ⓚ', 'l': 'ⓛ', 'm': 'ⓜ', 'n': 'ⓝ',
        'o': 'ⓞ', 'p': 'ⓟ', 'q': 'ⓠ', 'r': 'ⓡ', 's': 'ⓢ', 't': 'ⓣ', 'u': 'ⓤ',
        'v': 'ⓥ', 'w': 'ⓦ', 'x': 'ⓧ', 'y': 'ⓨ', 'z': 'ⓩ',
        'A': 'Ⓐ', 'B': 'Ⓑ', 'C': 'Ⓒ', 'D': 'Ⓓ', 'E': 'Ⓔ', 'F': 'Ⓕ', 'G': 'Ⓖ',
        'H': 'Ⓗ', 'I': 'Ⓘ', 'J': 'Ⓙ', 'K': 'Ⓚ', 'L': 'Ⓛ', 'M': 'Ⓜ', 'N': 'Ⓝ',
        'O': 'Ⓞ', 'P': 'Ⓟ', 'Q': 'Ⓠ', 'R': 'Ⓡ', 'S': 'Ⓢ', 'T': 'Ⓣ', 'U': 'Ⓤ',
        'V': 'Ⓥ', 'W': 'Ⓦ', 'X': 'Ⓧ', 'Y': 'Ⓨ', 'Z': 'Ⓩ'
    }
    
    def __init__(self):
        # Keywords that should be in small caps
        self.small_caps_keywords = ['cyber', 'king', 'vip', 'user', 'admin', 'owner', 
                                     'reseller', 'trial', 'premium', 'attack', 'bot',
                                     'master', 'status', 'active', 'expired', 'success', 
                                     'error', 'welcome', 'hello', 'commands', 'pricing',
                                     'plans', 'statistics', 'account', 'information']
    
    def text(self, message: str, style: str = "auto") -> str:
        """
        Apply font styling to text
        Commands (starting with /) are automatically excluded from styling
        """
        if style == "none":
            return message
        
        # Apply styling based on style parameter
        if style == "bold":
            return self._apply_bold_with_command_protection(message)
        elif style == "smallcaps":
            return self._apply_smallcaps_with_command_protection(message)
        elif style == "altcaps":
            return self._apply_altcaps_with_command_protection(message)
        elif style == "bubble":
            return self._apply_bubble(message)
        else:  # auto
            return self._apply_auto_style_with_command_protection(message)
    
    def _apply_bold_with_command_protection(self, text: str) -> str:
        """Apply bold but protect commands"""
        result = []
        i = 0
        while i < len(text):
            if text[i] == '/' and i + 1 < len(text):
                # Found a command, copy as-is
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == '/' or text[j] == ' ' or text[j] == '_' or text[j] == '@' or text[j] == '.'):
                    if text[j] == ' ':
                        break
                    j += 1
                result.append(text[i:j])
                i = j
            else:
                # Apply bold to normal character
                char = text[i]
                if char in self.BOLD_MAP:
                    result.append(self.BOLD_MAP[char])
                else:
                    result.append(char)
                i += 1
        return ''.join(result)
    
    def _apply_smallcaps_with_command_protection(self, text: str) -> str:
        """Apply smallcaps but protect commands"""
        result = []
        i = 0
        while i < len(text):
            if text[i] == '/' and i + 1 < len(text):
                # Found a command, copy as-is
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == '/' or text[j] == ' ' or text[j] == '_' or text[j] == '@' or text[j] == '.'):
                    if text[j] == ' ':
                        break
                    j += 1
                result.append(text[i:j])
                i = j
            else:
                # Apply smallcaps to normal character
                char = text[i]
                if char in self.SMALL_CAPS_MAP:
                    result.append(self.SMALL_CAPS_MAP[char])
                else:
                    result.append(char)
                i += 1
        return ''.join(result)
    
    def _apply_altcaps_with_command_protection(self, text: str) -> str:
        """Apply alt smallcaps but protect commands"""
        result = []
        i = 0
        while i < len(text):
            if text[i] == '/' and i + 1 < len(text):
                # Found a command, copy as-is
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == '/' or text[j] == ' ' or text[j] == '_' or text[j] == '@' or text[j] == '.'):
                    if text[j] == ' ':
                        break
                    j += 1
                result.append(text[i:j])
                i = j
            else:
                # Apply alt smallcaps to normal character
                char = text[i]
                if char in self.ALT_SMALL_CAPS_MAP:
                    result.append(self.ALT_SMALL_CAPS_MAP[char])
                else:
                    result.append(char)
                i += 1
        return ''.join(result)
    
    def _apply_bubble(self, text: str) -> str:
        """Apply bubble text"""
        result = []
        for char in text:
            if char in self.BUBBLE_MAP:
                result.append(self.BUBBLE_MAP[char])
            else:
                result.append(char)
        return ''.join(result)
    
    def _apply_auto_style_with_command_protection(self, text: str) -> str:
        """Auto style with command protection"""
        lines = text.split('\n')
        styled_lines = []
        
        for line in lines:
            # Check if line is a heading
            if '━━━━' in line or line.strip().startswith(('✅', '❌', '📋', '💰', '🎟️', '🤖', '🚫', '📊', '🔄')):
                styled_lines.append(self._style_heading_with_protection(line))
            else:
                styled_lines.append(self._style_normal_line_with_protection(line))
        
        return '\n'.join(styled_lines)
    
    def _style_heading_with_protection(self, line: str) -> str:
        """Style heading line while protecting commands"""
        # Split to preserve structure
        parts = re.split(r'([✅❌📋💰🎟️🤖🚫📊🔄━━━]+)', line)
        styled_parts = []
        
        for part in parts:
            if part and not part.startswith(('✅', '❌', '📋', '💰', '🎟️', '🤖', '🚫', '📊', '🔄', '━')):
                # This is text that might need bolding
                if part.strip() and len(part.strip()) > 1:
                    styled_parts.append(self._apply_bold_with_command_protection(part))
                else:
                    styled_parts.append(part)
            else:
                styled_parts.append(part)
        
        return ''.join(styled_parts)
    
    def _style_normal_line_with_protection(self, line: str) -> str:
        """Style normal line while protecting commands"""
        # Apply smallcaps to entire line (commands will be protected inside)
        return self._apply_smallcaps_with_command_protection(line)
    
    def bold(self, text: str) -> str:
        """Apply Mathematical Bold (𝐇𝐞𝐥𝐥𝐨 style) - commands protected"""
        return self._apply_bold_with_command_protection(text)
    
    def smallcaps(self, text: str) -> str:
        """Apply Small Caps (ʙᴏᴛ ᴍᴀsᴛᴇʀ style) - commands protected"""
        return self._apply_smallcaps_with_command_protection(text)
    
    def alt_smallcaps(self, text: str) -> str:
        """Apply Alternative Small Caps (ᴄʏʙᴇʀ ᴋɪɴɢ style) - commands protected"""
        return self._apply_altcaps_with_command_protection(text)
    
    def bubble(self, text: str) -> str:
        """Apply Bubble text - commands protected"""
        return self._apply_bubble(text)
    
    def heading(self, text: str) -> str:
        """Alias for bold (for headings) - commands protected"""
        return self.bold(text)
    
    def normal(self, text: str) -> str:
        """Alias for smallcaps (for normal text) - commands protected"""
        return self.smallcaps(text)
    
    def vip(self, text: str) -> str:
        """Alias for alt_smallcaps (for VIP/username text) - commands protected"""
        return self.alt_smallcaps(text)
    
    def format_username(self, username: str) -> str:
        """Format username with alt smallcaps"""
        if username:
            return self.alt_smallcaps(f"@{username}")
        return self.alt_smallcaps("N/A")
    
    def format_status(self, status: str) -> str:
        """Format status text"""
        status_lower = status.lower()
        if 'active' in status_lower or 'approved' in status_lower:
            return f"✅ {self.smallcaps(status)}"
        elif 'expired' in status_lower or 'blocked' in status_lower:
            return f"❌ {self.smallcaps(status)}"
        else:
            return self.smallcaps(status)
    
    def format_command(self, command: str) -> str:
        """Format command text - returns as is (no font styling)"""
        return command


# Global instance
font_formatter = FontFormatter()

# Simple wrapper functions for easy use
def format_text(text: str, style: str = "auto") -> str:
    """Quick function to format text - commands automatically protected"""
    return font_formatter.text(text, style)

def heading(text: str) -> str:
    """Quick heading formatter (𝐁𝐨𝐥𝐝 style) - commands protected"""
    return font_formatter.heading(text)

def smallcaps(text: str) -> str:
    """Quick smallcaps formatter (ʙᴏᴛ style) - commands protected"""
    return font_formatter.smallcaps(text)

def altcaps(text: str) -> str:
    """Quick alt smallcaps formatter (ᴄʏʙᴇʀ style) - commands protected"""
    return font_formatter.alt_smallcaps(text)

def vip(text: str) -> str:
    """VIP text formatter (ᴄʏʙᴇʀ ᴋɪɴɢ style) - commands protected"""
    return font_formatter.vip(text)

def bubble(text: str) -> str:
    """Bubble text formatter - commands protected"""
    return font_formatter.bubble(text)

# Backward compatibility
def small(text: str) -> str:
    """Alias for altcaps - commands protected"""
    return font_formatter.alt_smallcaps(text)