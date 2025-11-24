#!/usr/bin/env python3
"""
Basic syntax and structure test for RL agents.
This test verifies the Python syntax without external dependencies.
"""

import ast
import sys
from pathlib import Path

def check_python_syntax(file_path):
    """Check if a Python file has valid syntax."""
    try:
        with open(file_path, 'r') as f:
            content = f.read()
        
        # Parse the AST to check syntax
        ast.parse(content)
        return True, "Syntax OK"
    except SyntaxError as e:
        return False, f"Syntax error: {e}"
    except Exception as e:
        return False, f"Error: {e}"

def test_all_files():
    """Test all Python files in the RL module."""
    rl_dir = Path("src/trading_env/rl")
    
    if not rl_dir.exists():
        return False, "RL module directory not found"
    
    files_to_test = list(rl_dir.glob("*.py"))
    results = []
    
    for file_path in files_to_test:
        is_valid, message = check_python_syntax(file_path)
        results.append((file_path.name, is_valid, message))
    
    return results

def main():
    """Run syntax tests."""
    print("Testing RL module syntax...")
    print("=" * 50)
    
    results = test_all_files()
    
    if isinstance(results, tuple):
        print(f"❌ {results[1]}")
        return 1
    
    passed = 0
    total = len(results)
    
    for filename, is_valid, message in results:
        status = "✓" if is_valid else "✗"
        print(f"{status} {filename}: {message}")
        if is_valid:
            passed += 1
    
    print("=" * 50)
    print(f"Files with valid syntax: {passed}/{total}")
    
    if passed == total:
        print("🎉 All files have valid syntax!")
        return 0
    else:
        print("❌ Some files have syntax errors!")
        return 1

if __name__ == "__main__":
    exit(main())