"""
Script to run the complete Titanic prediction pipeline
"""

import subprocess
import sys
from pathlib import Path

def run_command(command, description):
    """Run a command and display status"""
    print("\n" + "="*70)
    print(f"  {description}")
    print("="*70)
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✅ Success!")
            if result.stdout:
                print(result.stdout)
        else:
            print("❌ Error occurred!")
            if result.stderr:
                print(result.stderr)
            return False
            
    except Exception as e:
        print(f"❌ Exception: {str(e)}")
        return False
    
    return True


def main():
    """Run the complete pipeline"""
    
    print("\n" + "🚢"*35)
    print("  TITANIC SURVIVAL PREDICTION - COMPLETE PIPELINE")
    print("🚢"*35)
    
    # Create necessary directories
    print("\n📁 Creating project directories...")
    Path("processed").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/figures").mkdir(exist_ok=True)
    print("✅ Directories created!")
    
    # Step 1: Preprocessing
    if not run_command(
        f"{sys.executable} preprocessing.py",
        "STEP 1: Data Preprocessing & Feature Engineering"
    ):
        print("\n❌ Pipeline stopped due to error in preprocessing")
        return
    
    # Step 2: Model Training
    if not run_command(
        f"{sys.executable} train_models.py",
        "STEP 2: Model Training & Evaluation"
    ):
        print("\n❌ Pipeline stopped due to error in model training")
        return
    
    # Step 3: Model Explainability
    if not run_command(
        f"{sys.executable} explainability.py",
        "STEP 3: Model Explainability (SHAP & LIME)"
    ):
        print("\n❌ Pipeline stopped due to error in explainability")
        return
    
    # Final Summary
    print("\n" + "="*70)
    print("  ✅ PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    print("\n📊 Generated Outputs:")
    print("  • Processed data in 'processed/' directory")
    print("  • Trained models in 'models/' directory")
    print("  • Visualizations in 'reports/' directory")
    
    print("\n🚀 Next Steps:")
    print("  1. Launch the web application:")
    print("     streamlit run app.py")
    print("\n  2. Or explore the Jupyter notebook:")
    print("     jupyter notebook Titanic_Analysis.ipynb")
    
    print("\n" + "🎉"*35)
    print("  Thank you for using the Titanic Prediction System!")
    print("🎉"*35 + "\n")


if __name__ == "__main__":
    main()
