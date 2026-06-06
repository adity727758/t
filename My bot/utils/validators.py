import re

BLOCKED_PORTS = {8700, 20000, 443, 17500, 9031, 20002, 20001}
MIN_PORT = 1
MAX_PORT = 65535

def is_port_blocked(port: int) -> bool:
    return port in BLOCKED_PORTS

def get_blocked_ports_list() -> str:
    return ", ".join(str(port) for port in sorted(BLOCKED_PORTS))

def validate_ip(ip: str) -> bool:
    ip_pattern = re.compile(r'^(\d{1,3}\.){3}\d{1,3}$')
    return bool(ip_pattern.match(ip))

def validate_port(port: int) -> bool:
    return MIN_PORT <= port <= MAX_PORT

def validate_duration(duration: int, min_duration: int, max_duration: int) -> tuple:
    if duration < min_duration:
        return False, f"Minimum is {min_duration} seconds"
    if duration > max_duration:
        return True, max_duration  # Auto-adjust
    return True, duration