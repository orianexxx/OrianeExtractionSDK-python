#!/bin/bash

# Release script for Oriane Extraction SDK
# This script handles the release process and sets up development workflow

set -e  # Exit on any error

echo "🚀 Starting release process for version 1.0.0..."

# Step 1: Add all changes to git
echo "📝 Adding all changes to git..."
git add .

# Step 2: Commit changes with release message
echo "💾 Committing changes..."
git commit -m "Release v1.0.0: First stable release

- Added comprehensive testing suite
- Implemented GPU-accelerated processing pipeline
- Added frame extraction and deduplication capabilities
- Added border crop processing
- Implemented robust error handling
- Added configuration management via .env files
- Updated documentation and examples
- Removed deprecated test runner"

# Step 3: Create and push release tag
echo "🏷️  Creating release tag..."
git tag -a "v1.0.0" -m "Release v1.0.0 - First stable release"

# Step 4: Push changes and tags to origin
echo "🌐 Pushing changes and tags to origin..."
git push origin main
git push origin v1.0.0

# Step 5: Create development branch
echo "🌱 Creating development branch..."
git checkout -b dev

# Step 6: Push development branch
echo "🌿 Pushing development branch..."
git push -u origin dev

# Step 7: Switch back to main for final confirmation
echo "🔄 Switching back to main branch..."
git checkout main

echo "✅ Release process completed successfully!"
echo ""
echo "📊 Summary:"
echo "  - Version 1.0.0 released and tagged"
echo "  - Changes pushed to main branch"
echo "  - Development branch 'dev' created and pushed"
echo "  - Currently on main branch"
echo ""
echo "🎯 Next steps:"
echo "  - For future development, switch to dev branch: git checkout dev"
echo "  - Create feature branches from dev: git checkout -b feature/your-feature"
echo "  - Merge features back to dev, then periodically merge dev to main for releases"
echo ""
echo "🎉 First stable release is now live!"
