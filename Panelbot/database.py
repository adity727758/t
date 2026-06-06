import os
from pymongo import MongoClient
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv('MONGO_URI')
DB_NAME = os.getenv('DB_NAME')

# Helper function to get current time
def get_current_time():
    """Get current datetime"""
    return datetime.now()

class Database:
    def __init__(self):
        try:
            self.client = MongoClient(MONGO_URI)
            self.db = self.client[DB_NAME]
            
            # Collections
            self.owners = self.db['owners']
            self.resellers = self.db['resellers']
            self.keys_stock = self.db['keys_stock']
            self.sold_keys = self.db['sold_keys']
            self.key_logs = self.db['key_logs']
            self.added_keys_log = self.db['added_keys_log']
            
            # APK Collections
            self.apk_files = self.db['apk_files']
            self.apk_downloads = self.db['apk_downloads']
            self.blocked_users = self.db['blocked_users']
            
            # Initialize indexes and migrate data
            self._create_indexes()
            self._migrate_existing_data()
            print("✅ Database connected successfully!")
        except Exception as e:
            print(f"❌ Database connection error: {e}")
            raise
    
    def _create_indexes(self):
        try:
            # Existing indexes
            self.keys_stock.create_index([('key', 1)], unique=True)
            self.keys_stock.create_index([('validity_type', 1), ('validity_value', 1)])
            self.key_logs.create_index([('sold_at', -1)])
            self.sold_keys.create_index([('sold_at', -1)])
            self.sold_keys.create_index([('sold_by', 1)])
            self.added_keys_log.create_index([('added_at', -1)])
            self.added_keys_log.create_index([('added_by', 1)])
            self.resellers.create_index([('user_id', 1)], unique=True)
            self.owners.create_index([('user_id', 1)], unique=True)
            
            # APK indexes
            self.apk_files.create_index([('file_name', 1)], unique=True)
            self.apk_files.create_index([('uploaded_at', -1)])
            self.apk_files.create_index([('is_active', 1)])
            self.apk_downloads.create_index([('downloaded_at', -1)])
            self.apk_downloads.create_index([('user_id', 1)])
            self.apk_downloads.create_index([('apk_name', 1)])
            self.blocked_users.create_index([('user_id', 1)], unique=True)
            
            print("✅ Database indexes created")
        except Exception as e:
            print(f"⚠️ Index creation warning: {e}")
    
    def _migrate_existing_data(self):
        """Migrate existing resellers to have all required fields"""
        try:
            # Update all resellers to have missing fields
            self.resellers.update_many(
                {'total_keys_sold': {'$exists': False}},
                {'$set': {'total_keys_sold': 0, 'total_revenue': 0}}
            )
            
            # Add total_keys_added field
            self.resellers.update_many(
                {'total_keys_added': {'$exists': False}},
                {'$set': {'total_keys_added': 0}}
            )
            
            # Add expiry_date if missing (default 30 days from now)
            self.resellers.update_many(
                {'expiry_date': {'$exists': False}},
                {'$set': {'expiry_date': datetime.now() + timedelta(days=30)}}
            )
            
            # Add added_at if missing
            self.resellers.update_many(
                {'added_at': {'$exists': False}},
                {'$set': {'added_at': datetime.now()}}
            )
            
            # Add balance if missing
            self.resellers.update_many(
                {'balance': {'$exists': False}},
                {'$set': {'balance': 0}}
            )
            
            # Add daily_stats if missing
            self.resellers.update_many(
                {'daily_stats': {'$exists': False}},
                {'$set': {'daily_stats': {}}}
            )
            
            # Add total_keys_added for owners
            self.owners.update_many(
                {'total_keys_added': {'$exists': False}},
                {'$set': {'total_keys_added': 0}}
            )
            
            print("✅ Database migration completed")
        except Exception as e:
            print(f"⚠️ Migration warning: {e}")
    
    # ============ OWNER MANAGEMENT ============
    def add_owner(self, user_id, username=None):
        try:
            if not self.is_owner(user_id):
                self.owners.insert_one({
                    'user_id': user_id,
                    'username': username,
                    'added_at': datetime.now(),
                    'added_by': os.getenv('MAIN_OWNER_ID'),
                    'total_keys_added': 0
                })
                return True
            return False
        except Exception as e:
            print(f"Error adding owner: {e}")
            return False
    
    def remove_owner(self, user_id):
        try:
            main_owner = int(os.getenv('MAIN_OWNER_ID'))
            if user_id == main_owner:
                return False
            result = self.owners.delete_one({'user_id': user_id})
            return result.deleted_count > 0
        except Exception as e:
            print(f"Error removing owner: {e}")
            return False
    
    def get_owner(self, user_id):
        try:
            return self.owners.find_one({'user_id': user_id}, {'_id': 0})
        except:
            return None
    
    def is_owner(self, user_id):
        try:
            return self.owners.find_one({'user_id': user_id}) is not None
        except:
            return False
    
    def is_main_owner(self, user_id):
        try:
            return user_id == int(os.getenv('MAIN_OWNER_ID'))
        except:
            return False
    
    def get_all_owners(self):
        try:
            return list(self.owners.find({}, {'_id': 0}))
        except:
            return []
    
    # ============ RESELLER MANAGEMENT ============
    def add_reseller(self, user_id, username, balance, expiry_days):
        try:
            expiry_date = datetime.now() + timedelta(days=expiry_days)
            
            self.resellers.update_one(
                {'user_id': user_id},
                {'$set': {
                    'username': username,
                    'balance': balance,
                    'expiry_date': expiry_date,
                    'added_at': datetime.now(),
                    'total_keys_sold': 0,
                    'total_keys_added': 0,
                    'total_revenue': 0,
                    'daily_stats': {}
                }},
                upsert=True
            )
            return True
        except Exception as e:
            print(f"Error adding reseller: {e}")
            return False
    
    def remove_reseller(self, user_id):
        try:
            result = self.resellers.delete_one({'user_id': user_id})
            return result.deleted_count > 0
        except Exception as e:
            print(f"Error removing reseller: {e}")
            return False
    
    def is_reseller(self, user_id):
        try:
            reseller = self.resellers.find_one({'user_id': user_id})
            if not reseller:
                return False
            expiry_date = reseller.get('expiry_date')
            if expiry_date and expiry_date < datetime.now():
                self.remove_reseller(user_id)
                return False
            return True
        except:
            return False
    
    def get_reseller(self, user_id):
        try:
            reseller = self.resellers.find_one({'user_id': user_id}, {'_id': 0})
            if reseller:
                if 'total_keys_sold' not in reseller:
                    reseller['total_keys_sold'] = 0
                if 'total_keys_added' not in reseller:
                    reseller['total_keys_added'] = 0
                if 'total_revenue' not in reseller:
                    reseller['total_revenue'] = 0
                if 'balance' not in reseller:
                    reseller['balance'] = 0
                if 'daily_stats' not in reseller:
                    reseller['daily_stats'] = {}
            return reseller
        except:
            return None
    
    def get_all_resellers(self):
        try:
            resellers = list(self.resellers.find({}, {'_id': 0}))
            for reseller in resellers:
                if 'total_keys_sold' not in reseller:
                    reseller['total_keys_sold'] = 0
                if 'total_keys_added' not in reseller:
                    reseller['total_keys_added'] = 0
                if 'total_revenue' not in reseller:
                    reseller['total_revenue'] = 0
                if 'balance' not in reseller:
                    reseller['balance'] = 0
                if 'daily_stats' not in reseller:
                    reseller['daily_stats'] = {}
            return resellers
        except:
            return []
    
    def update_reseller_balance(self, user_id, new_balance):
        try:
            self.resellers.update_one(
                {'user_id': user_id},
                {'$set': {'balance': new_balance}}
            )
            return True
        except:
            return False
    
    def deduct_balance(self, user_id, amount):
        try:
            reseller = self.get_reseller(user_id)
            if reseller and reseller.get('balance', 0) >= amount:
                self.resellers.update_one(
                    {'user_id': user_id},
                    {'$inc': {'balance': -amount, 'total_revenue': amount, 'total_keys_sold': 1}}
                )
                return True
            return False
        except:
            return False
    
    def increment_keys_added(self, user_id):
        """Increment total keys added count for a reseller/owner"""
        try:
            result = self.resellers.update_one(
                {'user_id': user_id},
                {'$inc': {'total_keys_added': 1}}
            )
            if result.modified_count == 0:
                self.owners.update_one(
                    {'user_id': user_id},
                    {'$inc': {'total_keys_added': 1}}
                )
            return True
        except:
            return False
    
    # ============ KEY STOCK MANAGEMENT ============
    def add_key_to_stock(self, key, validity_type, validity_value, price, added_by):
        """Add key to stock"""
        try:
            # Check if key already exists
            existing = self.keys_stock.find_one({'key': key})
            if existing:
                return False, "Key already exists!"
            
            self.keys_stock.insert_one({
                'key': key,
                'validity_type': validity_type,
                'validity_value': validity_value,
                'price': price,
                'added_by': added_by,
                'added_at': datetime.now(),
                'sold': False,
                'sold_to': None,
                'sold_at': None,
                'sold_by': None
            })
            
            # Log added key
            self.added_keys_log.insert_one({
                'key': key,
                'validity_type': validity_type,
                'validity_value': validity_value,
                'price': price,
                'added_by': added_by,
                'added_at': datetime.now()
            })
            
            # Increment added count
            self.increment_keys_added(added_by)
            
            return True, "Key added successfully"
        except Exception as e:
            print(f"Error adding key: {e}")
            return False, str(e)
    
    def remove_key_from_stock(self, key):
        try:
            result = self.keys_stock.delete_one({'key': key, 'sold': False})
            return result.deleted_count > 0
        except:
            return False
    
    def get_key_from_stock(self, validity_type, validity_value):
        """Get available key from stock"""
        try:
            return self.keys_stock.find_one({
                'validity_type': validity_type,
                'validity_value': validity_value,
                'sold': False
            })
        except:
            return None
    
    def get_key_price(self, validity_type, validity_value):
        try:
            key = self.keys_stock.find_one({
                'validity_type': validity_type,
                'validity_value': validity_value,
                'sold': False
            })
            return key['price'] if key else None
        except:
            return None
    
    def get_stock_count(self, validity_type=None, validity_value=None):
        try:
            query = {'sold': False}
            if validity_type:
                query['validity_type'] = validity_type
            if validity_value:
                query['validity_value'] = validity_value
            return self.keys_stock.count_documents(query)
        except:
            return 0
    
    def get_all_stock(self):
        try:
            return list(self.keys_stock.find({'sold': False}, {'_id': 0}))
        except:
            return []
    
    def clear_all_stock(self):
        """Clear all unsold keys from stock (for testing)"""
        try:
            result = self.keys_stock.delete_many({'sold': False})
            return result.deleted_count
        except:
            return 0
    
    # ============ ADDED KEYS MANAGEMENT ============
    def get_all_added_keys(self, limit=50):
        try:
            return list(self.added_keys_log.find({}, {'_id': 0}).sort('added_at', -1).limit(limit))
        except:
            return []
    
    def get_added_keys_by_user(self, user_id, limit=50):
        try:
            return list(self.added_keys_log.find({'added_by': user_id}, {'_id': 0}).sort('added_at', -1).limit(limit))
        except:
            return []
    
    def get_added_keys_summary(self):
        try:
            total_added = self.added_keys_log.count_documents({})
            
            added_by_user = self.added_keys_log.aggregate([
                {'$group': {'_id': '$added_by', 'count': {'$sum': 1}}},
                {'$sort': {'count': -1}}
            ])
            
            added_by_type = self.added_keys_log.aggregate([
                {'$group': {
                    '_id': {'type': '$validity_type', 'value': '$validity_value'},
                    'count': {'$sum': 1},
                    'total_value': {'$sum': '$price'}
                }},
                {'$sort': {'count': -1}}
            ])
            
            return {
                'total_added': total_added,
                'added_by_user': list(added_by_user),
                'added_by_type': list(added_by_type)
            }
        except:
            return {'total_added': 0, 'added_by_user': [], 'added_by_type': []}
    
    # ============ SELL KEY ============
    def sell_key(self, key, reseller_id, user_id):
        """Sell a key from stock to user - Owners get FREE keys (no balance check)"""
        try:
            key_data = self.keys_stock.find_one({'key': key, 'sold': False})
            
            if not key_data:
                return False, "Key not found or already sold!"
            
            price = key_data['price']
            
            # Check if user is owner (FREE keys) or reseller (needs balance)
            from utils import is_owner
            if not is_owner(reseller_id):
                # Only deduct balance for resellers (non-owners)
                if price > 0:
                    if not self.deduct_balance(reseller_id, price):
                        return False, "Insufficient balance!"
            
            # Mark key as sold
            self.keys_stock.update_one(
                {'key': key},
                {'$set': {
                    'sold': True,
                    'sold_to': user_id,
                    'sold_at': datetime.now(),
                    'sold_by': reseller_id
                }}
            )
            
            # Add to sold keys
            self.sold_keys.insert_one({
                'key': key,
                'validity_type': key_data['validity_type'],
                'validity_value': key_data['validity_value'],
                'price': price,
                'sold_by': reseller_id,
                'sold_to': user_id,
                'sold_at': datetime.now()
            })
            
            # Log sale
            self.key_logs.insert_one({
                'key': key,
                'validity_type': key_data['validity_type'],
                'validity_value': key_data['validity_value'],
                'price': price,
                'sold_by': reseller_id,
                'sold_to': user_id,
                'sold_at': datetime.now()
            })
            
            # Update daily stats (only for resellers)
            if not is_owner(reseller_id):
                date_str = datetime.now().strftime('%Y-%m-%d')
                self.resellers.update_one(
                    {'user_id': reseller_id},
                    {'$inc': {f'daily_stats.{date_str}': 1}}
                )
            
            if is_owner(reseller_id):
                return True, f"🎉 FREE KEY! 🎉\n\n🔑 Key: {key}\n📅 Validity: {key_data['validity_value']} {key_data['validity_type']}(s)\n💰 Price: FREE for Owner!"
            else:
                return True, f"🎉 KEY PURCHASED! 🎉\n\n🔑 Key: {key}\n📅 Validity: {key_data['validity_value']} {key_data['validity_type']}(s)\n💰 Price: ₹{price}"
        except Exception as e:
            return False, f"Error: {str(e)}"
    
    def check_key(self, key):
        try:
            return self.keys_stock.find_one({'key': key}, {'_id': 0})
        except:
            return None
    
    # ============ SOLD KEYS MANAGEMENT ============
    def get_all_sold_keys(self, limit=50):
        try:
            return list(self.sold_keys.find({}, {'_id': 0}).sort('sold_at', -1).limit(limit))
        except:
            return []
    
    def get_sold_keys_by_reseller(self, reseller_id, limit=50):
        try:
            return list(self.sold_keys.find({'sold_by': reseller_id}, {'_id': 0}).sort('sold_at', -1).limit(limit))
        except:
            return []
    
    def get_sold_keys_by_date(self, days=7):
        try:
            cutoff_date = datetime.now() - timedelta(days=days)
            return list(self.sold_keys.find({'sold_at': {'$gte': cutoff_date}}, {'_id': 0}).sort('sold_at', -1))
        except:
            return []
    
    def get_sold_keys_summary(self):
        try:
            total_sold = self.sold_keys.count_documents({})
            
            revenue_result = self.sold_keys.aggregate([
                {'$group': {'_id': None, 'total': {'$sum': '$price'}}}
            ])
            total_revenue = list(revenue_result)[0]['total'] if revenue_result else 0
            
            sales_by_reseller = self.sold_keys.aggregate([
                {'$group': {
                    '_id': '$sold_by',
                    'count': {'$sum': 1},
                    'revenue': {'$sum': '$price'}
                }},
                {'$sort': {'count': -1}}
            ])
            
            return {
                'total_sold': total_sold,
                'total_revenue': total_revenue,
                'sales_by_reseller': list(sales_by_reseller)
            }
        except:
            return {'total_sold': 0, 'total_revenue': 0, 'sales_by_reseller': []}
    
    # ============ STATISTICS ============
    def get_reseller_stats(self, reseller_id):
        try:
            reseller = self.get_reseller(reseller_id)
            if not reseller:
                return None
            
            keys_sold = list(self.key_logs.find({'sold_by': reseller_id}, {'_id': 0}))
            
            stats = {
                '1day': 0, '2day': 0, '3day': 0, '4day': 0, '5day': 0,
                '6day': 0, '7day': 0, '8day': 0, '9day': 0, '10day': 0,
                '15day': 0, '20day': 0, '30day': 0, '60day': 0,
                '5hour': 0, '12hour': 0
            }
            
            for key in keys_sold:
                if key['validity_type'] == 'day':
                    stat_key = f"{key['validity_value']}day"
                else:
                    stat_key = f"{key['validity_value']}hour"
                
                if stat_key in stats:
                    stats[stat_key] += 1
            
            return {
                'balance': reseller.get('balance', 0),
                'total_keys_sold': reseller.get('total_keys_sold', 0),
                'total_keys_added': reseller.get('total_keys_added', 0),
                'total_revenue': reseller.get('total_revenue', 0),
                'stats': stats
            }
        except:
            return None
    
    def get_all_resellers_stats(self):
        try:
            resellers = self.get_all_resellers()
            all_stats = {}
            
            for reseller in resellers:
                try:
                    stats = self.get_reseller_stats(reseller['user_id'])
                    if stats:
                        all_stats[reseller['user_id']] = {
                            'username': reseller.get('username'),
                            'balance': stats['balance'],
                            'total_keys_sold': stats['total_keys_sold'],
                            'total_keys_added': stats['total_keys_added'],
                            'total_revenue': stats['total_revenue'],
                            'breakdown': stats['stats']
                        }
                except:
                    continue
            
            return all_stats
        except:
            return {}
    
    # ============ APK MANAGEMENT ============
    def add_apk_file(self, file_name, file_id, file_size, size_mb, uploaded_by, uploaded_by_name):
        """Add new APK file to database"""
        try:
            current_time = get_current_time()
            
            # Check if file already exists
            existing = self.apk_files.find_one({"file_name": file_name})
            if existing:
                # Update existing record
                self.apk_files.update_one(
                    {"file_name": file_name},
                    {
                        "$set": {
                            "file_id": file_id,
                            "file_size": file_size,
                            "size_mb": size_mb,
                            "uploaded_by": uploaded_by,
                            "uploaded_by_name": uploaded_by_name,
                            "uploaded_at": current_time,
                            "is_active": existing.get('is_active', False),
                            "updated": True
                        }
                    }
                )
                return True, "updated"
            else:
                # Insert new record
                apk_data = {
                    "file_name": file_name,
                    "file_id": file_id,
                    "file_size": file_size,
                    "size_mb": size_mb,
                    "uploaded_by": uploaded_by,
                    "uploaded_by_name": uploaded_by_name,
                    "uploaded_at": current_time,
                    "is_active": False,
                    "updated": False
                }
                self.apk_files.insert_one(apk_data)
                return True, "added"
        except Exception as e:
            print(f"❌ Error adding APK file: {e}")
            return False, str(e)
    
    def get_active_apk(self):
        """Get the active APK file"""
        try:
            active_apk = self.apk_files.find_one({"is_active": True})
            if not active_apk:
                # If no active APK, get the latest one
                active_apk = self.apk_files.find_one({}, sort=[("uploaded_at", -1)])
                if active_apk:
                    # Set this as active
                    self.apk_files.update_one(
                        {"_id": active_apk['_id']},
                        {"$set": {"is_active": True}}
                    )
            return active_apk
        except Exception as e:
            print(f"❌ Error getting active APK: {e}")
            return None
    
    def get_all_apk_files(self):
        """Get all APK files"""
        try:
            return list(self.apk_files.find().sort("uploaded_at", -1))
        except Exception as e:
            print(f"❌ Error getting all APK files: {e}")
            return []
    
    def delete_apk_file(self, file_name):
        """Delete APK file from database"""
        try:
            result = self.apk_files.delete_one({"file_name": file_name})
            return result.deleted_count > 0
        except Exception as e:
            print(f"❌ Error deleting APK file: {e}")
            return False
    
    def set_active_apk(self, file_name):
        """Set which APK is active"""
        try:
            # First check if file exists
            apk = self.apk_files.find_one({"file_name": file_name})
            if not apk:
                return False, "APK file not found"
            
            # Set all APKs to inactive
            self.apk_files.update_many({}, {"$set": {"is_active": False}})
            
            # Set this APK to active
            self.apk_files.update_one(
                {"file_name": file_name},
                {"$set": {"is_active": True, "activated_at": get_current_time()}}
            )
            return True, "success"
        except Exception as e:
            print(f"❌ Error setting active APK: {e}")
            return False, str(e)
    
    def log_apk_download(self, user_id, username, apk_id, apk_name):
        """Log APK download"""
        try:
            download_data = {
                "user_id": user_id,
                "username": username,
                "apk_id": apk_id,
                "apk_name": apk_name,
                "downloaded_at": get_current_time()
            }
            self.apk_downloads.insert_one(download_data)
            return True
        except Exception as e:
            print(f"❌ Error logging APK download: {e}")
            return False
    
    def get_apk_download_stats(self):
        """Get APK download statistics"""
        try:
            total_downloads = self.apk_downloads.count_documents({})
            
            # Downloads per APK
            downloads_per_apk = list(self.apk_downloads.aggregate([
                {"$group": {"_id": "$apk_name", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}}
            ]))
            
            # Downloads per user
            downloads_per_user = list(self.apk_downloads.aggregate([
                {"$group": {"_id": "$user_id", "count": {"$sum": 1}}},
                {"$sort": {"count": -1}},
                {"$limit": 10}
            ]))
            
            return {
                "total_downloads": total_downloads,
                "downloads_per_apk": downloads_per_apk,
                "top_users": downloads_per_user
            }
        except Exception as e:
            print(f"❌ Error getting APK download stats: {e}")
            return {"total_downloads": 0, "downloads_per_apk": [], "top_users": []}
    
    def get_apk_by_name(self, file_name):
        """Get APK file by name"""
        try:
            return self.apk_files.find_one({"file_name": file_name})
        except Exception as e:
            print(f"❌ Error getting APK by name: {e}")
            return None
    
    def get_apk_downloads_by_apk(self, apk_name):
        """Get download count for specific APK"""
        try:
            return self.apk_downloads.count_documents({"apk_name": apk_name})
        except Exception as e:
            print(f"❌ Error getting APK downloads: {e}")
            return 0
    
    # ============ USER BLOCKING ============
    def block_user(self, user_id, reason="No reason", blocked_by=None):
        """Block a user from using the bot"""
        try:
            self.blocked_users.update_one(
                {"user_id": user_id},
                {"$set": {
                    "reason": reason,
                    "blocked_by": blocked_by,
                    "blocked_at": get_current_time(),
                    "is_blocked": True
                }},
                upsert=True
            )
            return True
        except Exception as e:
            print(f"❌ Error blocking user: {e}")
            return False
    
    def unblock_user(self, user_id):
        """Unblock a user"""
        try:
            result = self.blocked_users.delete_one({"user_id": user_id})
            return result.deleted_count > 0
        except Exception as e:
            print(f"❌ Error unblocking user: {e}")
            return False
    
    def is_user_blocked(self, user_id):
        """Check if user is blocked"""
        try:
            blocked = self.blocked_users.find_one({"user_id": user_id})
            return blocked is not None
        except Exception as e:
            print(f"❌ Error checking blocked user: {e}")
            return False
    
    def get_blocked_users(self):
        """Get all blocked users"""
        try:
            return list(self.blocked_users.find({}, {'_id': 0}))
        except Exception as e:
            print(f"❌ Error getting blocked users: {e}")
            return []

# Initialize database
db = Database()
print("✅ Database initialized successfully!")