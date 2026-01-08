#!/bin/bash
# setup.sh - Initialize the MyBrain database

echo "🚀 Setting up MyBrain database..."

python3 setup_db.py

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Setup complete!"
    echo ""
    echo "Next steps:"
    echo "1. Edit user_profile.json with your settings"
    echo "2. Set initial ROWID in system_metadata via Adminer"
    echo "3. Run: python3 run_pipeline.py"
else
    echo ""
    echo "❌ Setup failed. Check the error messages above."
    exit 1
fi

