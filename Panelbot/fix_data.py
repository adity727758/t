# fix_data.py - Run this to fix existing data
from database import db
from datetime import datetime

print("🔧 Fixing database...")

# Remove any unsold keys that might be corrupted
print("📦 Checking stock...")
stock_count = db.keys_stock.count_documents({'sold': False})
print(f"Current stock count: {stock_count}")

# List all unsold keys
unsold_keys = list(db.keys_stock.find({'sold': False}, {'_id': 0, 'key': 1, 'validity_type': 1, 'validity_value': 1}))
print("\nUnsold keys in stock:")
for key in unsold_keys:
    print(f"  - {key.get('key')} ({key.get('validity_value')}{key.get('validity_type')})")

# Fix reseller stats
print("\n📊 Fixing reseller stats...")
db.resellers.update_many(
    {},
    {'$set': {
        'total_keys_sold': 0,
        'total_keys_added': 0,
        'total_revenue': 0
    }}
)

# Recalculate from logs
sold_logs = list(db.key_logs.find({}))
for log in sold_logs:
    db.resellers.update_one(
        {'user_id': log.get('sold_by')},
        {'$inc': {
            'total_keys_sold': 1,
            'total_revenue': log.get('price', 0)
        }}
    )

# Fix added keys count
added_logs = list(db.added_keys_log.find({}))
for log in added_logs:
    db.resellers.update_one(
        {'user_id': log.get('added_by')},
        {'$inc': {'total_keys_added': 1}}
    )
    db.owners.update_one(
        {'user_id': log.get('added_by')},
        {'$inc': {'total_keys_added': 1}},
        upsert=True
    )

print("✅ Database fix completed!")