# AuraCheck: AI Personality Analyzer

A premium, full-stack Machine Learning web application that predicts whether a writer is an **Introvert** or **Extrovert** based on their text using a **TF-IDF Vectorizer** and **Logistic Regression** classifier trained on the classic Kaggle Myers-Briggs (MBTI) dataset (~8,675 samples).

This project splits the architecture into:
1. **Backend**: FastAPI REST API (Python).
2. **Frontend**: Vite Dev Environment (Vanilla JS module).

---

## Folder Structure

```text
├── .vscode/
│   └── launch.json         # VS Code compound debugging launchers
├── data/
│   └── mbti_1.csv          # Raw MBTI dataset
├── model/
│   ├── model.pkl           # Trained classifier binary
│   ├── vectorizer.pkl      # Trained Vectorizer binary
│   └── model_metadata.json # Accuracy metrics & top coefficients
├── frontend/               # Node-based Vite Frontend Project
│   ├── src/
│   │   ├── main.js         # Frontend logic and DOM bindings
│   │   └── style.css       # Premium glassmorphism styles
│   ├── index.html          # Web UI layout (linked to main.js)
│   ├── vite.config.js      # Vite config (proxies /api to port 8000)
│   └── package.json        # NPM scripts and dependencies
├── download_data.py        # Dataset downloader script
├── train.py                # Model training script
├── main.py                 # FastAPI backend server (renamed from server.py)
├── requirements.txt        # Python dependencies
└── README.md               # Setup and usage guide
```

---

## How to Run in VS Code

You can run the frontend and backend simultaneously using the integrated VS Code launcher or manually via terminals.

### Method 1: Using the VS Code Run & Debug Panel (Recommended)
We have configured a compound launcher that boots both the backend and frontend at once.

1. Open **VS Code** -> **File** -> **Open Folder...** -> select the project folder `c:\Users\mahal\Desktop\personality project`.
2. Install Python packages: Open a VS Code terminal and run:
   ```bash
   pip install -r requirements.txt
   ```
3. Install frontend packages:
   ```bash
   cd frontend
   npm install
   ```
   *(Note: `npm install` has already been run for you by the agent in this directory)*
4. Go to the **Run & Debug** panel on the left sidebar (shortcut: `Ctrl + Shift + D`).
5. Select **"Run Full Stack (Backend + Frontend)"** from the dropdown menu at the top.
6. Click the green **Play (Start Debugging)** button or press `F5`.
7. This will automatically:
   - Launch the FastAPI server at `http://127.0.0.1:8000`.
   - Launch the Vite Dev Server at `http://localhost:5173`.
8. Open your browser and navigate to:
   👉 **[http://localhost:5173](http://localhost:5173)**

---

## Method 2: Manual Terminal Startup

If you prefer starting them manually in separate terminal tabs:

#### 1. Start Backend (Root directory)
In the root project directory, run:
```bash
uvicorn main:app --reload
```
This runs the API on `http://127.0.0.1:8000`.

#### 2. Start Frontend (frontend/ directory)
Open a new terminal tab, navigate to the `frontend/` folder, and run:
```bash
cd frontend
npm run dev
```
This runs the web server on `http://localhost:5173` and proxies all API requests (like `/api/predict`) to the backend running on port 8000.

---

## Re-training the Model (Optional)
The model is already trained and saved. If you wish to re-train:
1. Run in the root directory:
   ```bash
   python train.py
   ```
This will reload the training dataset, train the model, evaluate it, and write the updated weights back to the `model/` folder.
# User uploaded files
scholarship-management-backend/uploads/