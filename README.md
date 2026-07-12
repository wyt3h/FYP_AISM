Artificial Intelligence In Sustainability Marketing |
Final Year Project | 1211112194 - TEH WEI YUN
==================================================

1. PROJECT OVERVIEW
--------------------
Interactive Streamlit dashboard for analysing AI-driven sustainability
marketing performance, including ESG metrics visualisation and a
Random Forest classification model.

2. SOURCE CODE LOCATION
------------------------
GitHub: https://github.com/wyt3h/FYP_AISM

3. TOOLS REQUIRED
------------------
- Python 3.11 (or 3.10+) - https://www.python.org/downloads/
- pip (bundled with Python)
- (Optional) Git - https://git-scm.com/downloads

4. LIBRARIES / DEPENDENCIES
-----------------------------
Listed in requirements.txt:
- streamlit >= 1.32.0
- pandas >= 2.0.0
- numpy >= 1.26.0
- plotly >= 5.20.0
- scikit-learn >= 1.4.0

Install all at once with:
    pip install -r requirements.txt

5. DATASET
-----------
File: data/data.csv (included in the repository)
Source: "ESG & Financial Performance Dataset" by Shriyash Jagtap (Kaggle)
Download link: https://www.kaggle.com/datasets/shriyashjagtap/esg-and-financial-performance-dataset

To re-download the original file yourself:
- Go to the link above (Kaggle account required, free sign-up)
- Click "Download" to get the dataset as a ZIP
- Extract the CSV and place it in the /data folder as data.csv
   (replacing the existing file if needed)

6. HOW TO RUN
---------------
Option A - Windows (quickest):
- Extract/clone the project folder
- Double-click run_dashboard.bat
   (This runs: streamlit run scripts/app.py)

Option B - Manual (Windows/Mac/Linux):
- Open a terminal in the project root folder
- Create a virtual environment:
       python -m venv venv
       venv\Scripts\activate      (Windows)
       source venv/bin/activate   (Mac/Linux)
- Install dependencies:
       pip install -r requirements.txt
- Run the app:
       streamlit run scripts/app.py
- The dashboard opens automatically in your browser at
   http://localhost:8501

7. PROJECT STRUCTURE
----------------------
FYP_AISM/
|-- data/
|   `-- data.csv          (dataset)
|-- scripts/
|   `-- app.py             (main Streamlit application)
|-- requirements.txt       (Python dependencies)
|-- run_dashboard.bat      (Windows quick-launch script)
`-- README.txt             (this file)

8. CONTACT
-----------
Name: Teh Wei Yun
Student ID: 1211112194
Email: tehweiyun@gmail.com / 1211112194@student.mmu.edu.my
