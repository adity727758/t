#!/usr/bin/env python3
"""
API Key Manager - MongoDB Version
For Dummy API and Bot Integration
"""

import os
import uuid
import time
import random
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, OperationFailure

# Load environment
load_dotenv()

# MongoDB connection
MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "Noah")

# Connect to MongoDB
try:
    client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
    db = client[DATABASE_NAME]
    keys_collection = db["api_keys"]
    # Test connection
    client.admin.command('ping')
    print("✅ MongoDB connected successfully")
except Exception as e:
    print(f"❌ MongoDB connection error: {e}")
    keys_collection = None

class KeyManager:
    def __init__(self):
        self.keys_collection = keys_collection
        if self.keys_collection is not None:
            # Create indexes safely
            self._create_indexes()
    
    def _create_indexes(self):
        """Create indexes safely (handle existing indexes)"""
        try:
            # Check if collection exists, create if not
            if self.keys_collection is None:
                return
            
            # Drop existing index if exists (to avoid conflicts)
            try:
                self.keys_collection.drop_index("key_string_1")
                print("✅ Dropped existing key_string index")
            except:
                pass
            
            # Create new unique index
            self.keys_collection.create_index("key_string", unique=True)
            print("✅ Created key_string unique index")
            
            # Create other indexes
            self.keys_collection.create_index("owner")
            self.keys_collection.create_index("expires_at")
            self.keys_collection.create_index("is_active")
            print("✅ Created other indexes")
            
        except OperationFailure as e:
            print(f"⚠️ Index creation warning: {e}")
        except Exception as e:
            print(f"⚠️ Error creating indexes: {e}")
    
    def _generate_unique_key(self) -> str:
        """Generate a unique API key (always unique)"""
        # Use multiple components for guaranteed uniqueness
        timestamp_ms = int(time.time() * 1000)  # milliseconds for more uniqueness
        random_num = random.randint(100000, 999999)
        uuid_part1 = uuid.uuid4().hex[:8]
        uuid_part2 = uuid.uuid4().hex[:6]
        return f"KEY_{timestamp_ms}_{random_num}_{uuid_part1}{uuid_part2}"
    
    def generate_key(self, owner: str, max_concurrent: int = 1, 
                     max_duration: int = 240, min_duration: int = 30,
                     expires_in_hours: int = 24, max_attacks_per_hour: int = 10) -> Dict:
        """Generate a new API key"""
        
        if self.keys_collection is None:
            return {"success": False, "error": "Database connection failed"}
        
        # Generate unique key
        key_string = self._generate_unique_key()
        
        key_data = {
            "key_id": str(uuid.uuid4()),
            "key_string": key_string,
            "owner": owner,
            "created_at": datetime.now(),
            "expires_at": datetime.now() + timedelta(hours=expires_in_hours),
            "max_concurrent": max_concurrent,
            "max_duration": max_duration,
            "min_duration": min_duration,
            "max_attacks_per_hour": max_attacks_per_hour,
            "attack_count_today": 0,
            "total_attacks_used": 0,
            "last_reset": datetime.now(),
            "is_active": True,
            "created_by": "telegram_bot"
        }
        
        try:
            self.keys_collection.insert_one(key_data)
            return {
                "success": True,
                "key": key_string,
                "owner": owner,
                "max_concurrent": max_concurrent,
                "max_duration": max_duration,
                "min_duration": min_duration,
                "expires_at": key_data["expires_at"],
                "max_attacks_per_hour": max_attacks_per_hour
            }
        except DuplicateKeyError:
            # Extremely rare, try one more time with different key
            key_string = self._generate_unique_key()
            key_data["key_string"] = key_string
            try:
                self.keys_collection.insert_one(key_data)
                return {
                    "success": True,
                    "key": key_string,
                    "owner": owner,
                    "max_concurrent": max_concurrent,
                    "max_duration": max_duration,
                    "min_duration": min_duration,
                    "expires_at": key_data["expires_at"],
                    "max_attacks_per_hour": max_attacks_per_hour
                }
            except DuplicateKeyError:
                return {"success": False, "error": "Key generation failed, please try again"}
        except Exception as e:
            return {"success": False, "error": f"Database error: {str(e)}"}
    
    def validate_key(self, key_string: str) -> Tuple[bool, any]:
        """Validate if key exists and can be used"""
        if not key_string:
            return (False, "Missing API key")
        
        if self.keys_collection is None:
            return (False, "Database connection failed")
        
        try:
            key_data = self.keys_collection.find_one({"key_string": key_string})
        except Exception as e:
            return (False, f"Database error: {str(e)}")
        
        if not key_data:
            return (False, "Invalid API key")
        
        if not key_data.get("is_active", True):
            return (False, "Key is deactivated")
        
        expires_at = key_data.get("expires_at")
        if expires_at and datetime.now() > expires_at:
            return (False, f"Key expired on {expires_at.strftime('%Y-%m-%d %H:%M')}")
        
        # Reset counter if new hour
        last_reset = key_data.get("last_reset", key_data.get("created_at"))
        if (datetime.now() - last_reset).total_seconds() > 3600:
            try:
                self.keys_collection.update_one(
                    {"key_string": key_string},
                    {"$set": {"attack_count_today": 0, "last_reset": datetime.now()}}
                )
            except:
                pass
            attack_count = 0
        else:
            attack_count = key_data.get("attack_count_today", 0)
        
        max_attacks = key_data.get("max_attacks_per_hour", 10)
        if attack_count >= max_attacks:
            return (False, f"Rate limit exceeded! Max {max_attacks} attacks per hour")
        
        # Increment attack count
        try:
            self.keys_collection.update_one(
                {"key_string": key_string},
                {"$inc": {"attack_count_today": 1, "total_attacks_used": 1}}
            )
        except:
            pass
        
        return (True, key_data)
    
    def get_key_info(self, key_string: str) -> Optional[Dict]:
        """Get key information"""
        if self.keys_collection is None:
            return None
        
        try:
            key_data = self.keys_collection.find_one({"key_string": key_string})
        except Exception:
            return None
        
        if key_data:
            key_data["_id"] = str(key_data["_id"])
            if key_data.get("created_at"):
                key_data["created_at"] = key_data["created_at"].isoformat()
            if key_data.get("expires_at"):
                key_data["expires_at"] = key_data["expires_at"].isoformat()
            return key_data
        return None
    
    def list_all_keys(self, owner: str = None) -> list:
        """List all keys or filter by owner"""
        if self.keys_collection is None:
            return []
        
        query = {}
        if owner:
            query["owner"] = owner
        
        try:
            keys = list(self.keys_collection.find(query))
        except Exception:
            return []
        
        for key in keys:
            key["_id"] = str(key["_id"])
            if key.get("created_at"):
                key["created_at"] = key["created_at"].isoformat()
            if key.get("expires_at"):
                key["expires_at"] = key["expires_at"].isoformat()
                key["is_expired"] = datetime.now() > datetime.fromisoformat(key["expires_at"])
        return keys
    
    def deactivate_key(self, key_string: str) -> bool:
        """Deactivate a key"""
        if self.keys_collection is None:
            return False
        
        try:
            result = self.keys_collection.update_one(
                {"key_string": key_string},
                {"$set": {"is_active": False, "revoked_at": datetime.now()}}
            )
            return result.modified_count > 0
        except Exception:
            return False
    
    def activate_key(self, key_string: str) -> bool:
        """Activate a key"""
        if self.keys_collection is None:
            return False
        
        try:
            result = self.keys_collection.update_one(
                {"key_string": key_string},
                {"$set": {"is_active": True}}
            )
            return result.modified_count > 0
        except Exception:
            return False
    
    def extend_key(self, key_string: str, extra_hours: int) -> bool:
        """Extend key expiry"""
        if self.keys_collection is None:
            return False
        
        try:
            key_data = self.keys_collection.find_one({"key_string": key_string})
            if key_data:
                current_expiry = key_data.get("expires_at", datetime.now())
                new_expiry = current_expiry + timedelta(hours=extra_hours)
                result = self.keys_collection.update_one(
                    {"key_string": key_string},
                    {"$set": {"expires_at": new_expiry}}
                )
                return result.modified_count > 0
            return False
        except Exception:
            return False
    
    def update_key_limits(self, key_string: str, **kwargs) -> bool:
        """Update key limits"""
        if self.keys_collection is None:
            return False
        
        update_fields = {}
        allowed_fields = ["max_concurrent", "max_duration", "min_duration", 
                         "max_attacks_per_hour"]
        
        for field in allowed_fields:
            if field in kwargs:
                update_fields[field] = kwargs[field]
        
        if update_fields:
            try:
                result = self.keys_collection.update_one(
                    {"key_string": key_string},
                    {"$set": update_fields}
                )
                return result.modified_count > 0
            except Exception:
                return False
        return False
    
    def delete_expired_keys(self, days_old: int = 30) -> int:
        """Delete expired keys older than specified days"""
        if self.keys_collection is None:
            return 0
        
        old_date = datetime.now() - timedelta(days=days_old)
        try:
            result = self.keys_collection.delete_many({
                "expires_at": {"$lt": old_date},
                "is_active": False
            })
            return result.deleted_count
        except Exception:
            return 0
    
    def cleanup_empty_keys(self) -> int:
        """Delete keys with null key_string"""
        if self.keys_collection is None:
            return 0
        
        try:
            result = self.keys_collection.delete_many({"key_string": None})
            return result.deleted_count
        except Exception:
            return 0
    
    def get_stats(self) -> Dict:
        """Get overall statistics"""
        if self.keys_collection is None:
            return {"total_keys": 0, "active_keys": 0, "expired_keys": 0, "total_attacks": 0}
        
        try:
            total_keys = self.keys_collection.count_documents({})
            active_keys = self.keys_collection.count_documents({"is_active": True})
            expired_keys = self.keys_collection.count_documents({
                "expires_at": {"$lt": datetime.now()}
            })
            
            # Total attacks
            pipeline = [{"$group": {"_id": None, "total": {"$sum": "$total_attacks_used"}}}]
            result = list(self.keys_collection.aggregate(pipeline))
            total_attacks = result[0]["total"] if result else 0
            
            return {
                "total_keys": total_keys,
                "active_keys": active_keys,
                "expired_keys": expired_keys,
                "total_attacks": total_attacks
            }
        except Exception:
            return {"total_keys": 0, "active_keys": 0, "expired_keys": 0, "total_attacks": 0}