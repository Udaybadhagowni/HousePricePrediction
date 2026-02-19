# src/diagnose.py
import sys
import pkg_resources

print("=" * 60)
print("🔍 ENVIRONMENT DIAGNOSTIC")
print("=" * 60)

# Check Python version
print(f"\n📌 Python version: {sys.version}")
print(f"📌 Python executable: {sys.executor}")

# List required packages
required_packages = [
    'scikit-learn',
    'lightgbm',
    'fastapi',
    'uvicorn',
    'streamlit',
    'pandas',
    'numpy',
    'joblib',
    'category-encoders',
    'requests',
    'pydantic'
]

print("\n📦 Package Status:")
print("-" * 40)

for package in required_packages:
    try:
        if package == 'scikit-learn':
            import sklearn

            version = sklearn.__version__
            print(f"  ✅ {package}: {version}")
        elif package == 'category-encoders':
            import category_encoders

            version = category_encoders.__version__
            print(f"  ✅ {package}: {version}")
        else:
            module = __import__(package)
            version = getattr(module, '__version__', 'unknown')
            print(f"  ✅ {package}: {version}")
    except ImportError as e:
        print(f"  ❌ {package}: NOT INSTALLED")
    except Exception as e:
        print(f"  ⚠️ {package}: Error - {str(e)}")

# Check scikit-learn version specifically
try:
    import sklearn
    from sklearn.impute import SimpleImputer

    imp = SimpleImputer()
    print(f"\n📌 scikit-learn location: {sklearn.__file__}")
    print(f"📌 scikit-learn version: {sklearn.__version__}")

    if hasattr(imp, '_fill_dtype'):
        print("  ✅ SimpleImputer has _fill_dtype attribute (good for 1.2.2)")
    else:
        print("  ⚠️ SimpleImputer missing _fill_dtype (likely wrong version)")
except Exception as e:
    print(f"❌ Error checking scikit-learn: {e}")

print("\n" + "=" * 60)