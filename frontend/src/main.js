// App State
let currentTab = 'analyzer';
let isTraining = false;

// API Base URL - allows frontend to run separately from backend
const API_BASE = import.meta.env.VITE_API_BASE_URL || "";


// Sample Texts
const SAMPLES = {
    introvert: `Sometimes I just need to sit quietly in my room and read a book. I find that spending too much time in crowded places drains my energy completely. I love writing down my thoughts and analyzing my own emotions, as it helps me understand my inner mind better. I prefer one-on-one deep conversations over small talk at a loud party. I find great peace in solitude where I can think and imagine without external distractions.`,
    
    extrovert: `Hey everyone! We had such an absolutely amazing time at the event yesterday! The crowd was full of energy and it was so much fun meeting new friends, chatting, and dancing together! We should totally plan another group hangout or outdoor trip soon. Let's keep this awesome momentum going and get everyone in the team involved! Can't wait to see you all again at the party next weekend!`,
    
    balanced: `I enjoy going out to parties and meeting new people, but after a few hours of social activities, I also need some time alone to recharge my batteries and reflect on things. It is a nice balance between public engagement and private quiet time. I think both sides of my personality are valuable; I love sharing stories with groups but also value deep, silent thinking.`
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    // Bind Event Listeners
    document.getElementById('tab-analyzer').addEventListener('click', () => switchTab('analyzer'));
    document.getElementById('tab-insights').addEventListener('click', () => switchTab('insights'));
    
    document.getElementById('btn-sample-introvert').addEventListener('click', () => loadSample('introvert'));
    document.getElementById('btn-sample-extrovert').addEventListener('click', () => loadSample('extrovert'));
    document.getElementById('btn-sample-balanced').addEventListener('click', () => loadSample('balanced'));
    
    document.getElementById('btn-analyze').addEventListener('click', analyzeText);
    document.getElementById('btn-edit').addEventListener('click', enableEditMode);
    document.getElementById('btn-clear').addEventListener('click', clearText);
    document.getElementById('btn-retrain').addEventListener('click', triggerRetrain);

    // Initial API fetches
    fetchMetadata();
    checkTrainingStatus();
});

// Tab Navigation
function switchTab(tabId) {
    currentTab = tabId;
    
    // Toggle active class on tab buttons
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    document.getElementById(`tab-${tabId}`).classList.add('active');
    
    // Toggle active class on tab contents
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    document.getElementById(`section-${tabId}`).classList.add('active');
}

// Load Sample Text
function loadSample(type) {
    if (SAMPLES[type]) {
        enableEditMode();
        document.getElementById('text-input').value = SAMPLES[type];
        
        // Auto-run analysis for immediate feedback
        analyzeText();
    }
}

// Edit Mode vs Highlight Mode
function enableEditMode() {
    document.getElementById('text-input').classList.remove('hidden');
    document.getElementById('highlight-output').classList.add('hidden');
    
    document.getElementById('badge-write').classList.add('active');
    document.getElementById('badge-result').classList.remove('active');
    
    document.getElementById('btn-analyze').classList.remove('hidden');
    document.getElementById('btn-edit').classList.add('hidden');
}

function enableResultMode() {
    document.getElementById('text-input').classList.add('hidden');
    document.getElementById('highlight-output').classList.remove('hidden');
    
    document.getElementById('badge-write').classList.remove('active');
    document.getElementById('badge-result').classList.add('active');
    
    document.getElementById('btn-analyze').classList.add('hidden');
    document.getElementById('btn-edit').classList.remove('hidden');
}

// Clear input
function clearText() {
    document.getElementById('text-input').value = '';
    enableEditMode();
    
    // Hide results panel
    document.getElementById('results-placeholder').classList.remove('hidden');
    document.getElementById('results-display').classList.add('hidden');
}

// Text Analysis API Call
async function analyzeText() {
    const text = document.getElementById('text-input').value.trim();
    if (!text) {
        alert("Please enter some text to analyze.");
        return;
    }
    
    const analyzeBtn = document.getElementById('btn-analyze');
    const originalBtnText = analyzeBtn.innerHTML;
    analyzeBtn.disabled = true;
    analyzeBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing...';
    
    try {
        const response = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text: text })
        });
        
        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Server error occurred during analysis.");
        }
        
        const data = await response.json();
        renderResults(data, text);
        
    } catch (error) {
        alert(error.message);
        console.error(error);
    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = originalBtnText;
    }
}

// Render Results on Dashboard
function renderResults(data, originalText) {
    const isIntrovert = data.prediction === 'Introvert';
    
    // Update Banner Style
    const banner = document.getElementById('prediction-banner');
    const iconContainer = document.getElementById('pred-icon-container');
    
    banner.className = 'prediction-header ' + (isIntrovert ? 'theme-introvert' : 'theme-extrovert');
    
    if (isIntrovert) {
        iconContainer.innerHTML = '<i class="fa-solid fa-cloud-moon"></i>';
        document.getElementById('predicted-type').innerText = 'Introvert';
    } else {
        iconContainer.innerHTML = '<i class="fa-solid fa-fire-flame-curved"></i>';
        document.getElementById('predicted-type').innerText = 'Extrovert';
    }
    
    // Update Progress Gauge
    const intPct = data.introvert_percentage;
    const extPct = data.extrovert_percentage;
    
    document.getElementById('pct-introvert').innerText = intPct.toFixed(1);
    document.getElementById('pct-extrovert').innerText = extPct.toFixed(1);
    document.getElementById('gauge-fill').style.width = `${extPct}%`;
    
    // Update Metrics
    document.getElementById('metric-complexity').innerText = `${data.metrics.complexity_pct.toFixed(1)}%`;
    document.getElementById('metric-avg-len').innerText = data.metrics.avg_sentence_len.toFixed(1);
    document.getElementById('metric-exclamation').innerText = data.metrics.exclamations;
    
    // Render Profiles
    renderProfileBreakdown(data.prediction);
    
    // Render Highlighted Text
    renderHighlights(originalText, data.highlights);
    
    // Show results display
    document.getElementById('results-placeholder').classList.add('hidden');
    document.getElementById('results-display').classList.remove('hidden');
    
    // Switch workspace mode
    enableResultMode();
}

// Render Profile Descriptions
function renderProfileBreakdown(type) {
    const desc = document.getElementById('personality-desc');
    const tipsList = document.getElementById('personality-tips');
    
    tipsList.innerHTML = '';
    
    if (type === 'Introvert') {
        desc.innerHTML = `Your writing exhibits key indicators of an <strong>Introverted</strong> style. The machine learning model identified strong cognitive verbs, solitary settings, and words reflecting inward orientation. You likely process ideas internally before speaking and prefer high-quality, deep communication.`;
        
        const tips = [
            "Prepare written outlines or notes before group meetings to easily communicate your ideas.",
            "Schedule 'quiet times' during collaborative projects to recharge your mental energy.",
            "Establish personal boundaries to handle loud environments or continuous meetings."
        ];
        tips.forEach(t => {
            const li = document.createElement('li');
            li.innerText = t;
            tipsList.appendChild(li);
        });
    } else {
        desc.innerHTML = `Your writing exhibits key indicators of an <strong>Extroverted</strong> style. The machine learning model identified active verbs, social themes, group pronouns, and expressive punctuation. You likely process thoughts by talking them through and thrive on teamwork.`;
        
        const tips = [
            "Invite others into conversation by actively asking quieter team members for their input.",
            "Use written summaries or drafts to organize ideas before presenting them to reflective types.",
            "Balance team-oriented sessions with deep personal analysis to refine ideas individually."
        ];
        tips.forEach(t => {
            const li = document.createElement('li');
            li.innerText = t;
            tipsList.appendChild(li);
        });
    }
}

// Custom Highlighter
function renderHighlights(text, highlights) {
    const highlightOutput = document.getElementById('highlight-output');
    
    // Tokenize text keeping word boundaries and original formatting
    const tokens = text.split(/(\b\w+\b)/g);
    
    const elements = tokens.map(token => {
        const lowerToken = token.toLowerCase();
        if (highlights[lowerToken]) {
            const info = highlights[lowerToken];
            const coeff = info.coefficient;
            const sign = coeff > 0 ? '+' : '';
            return `<span class="highlight-word ${info.type}" data-coeff="Weight: ${sign}${coeff.toFixed(3)}">${token}</span>`;
        }
        return token;
    });
    
    highlightOutput.innerHTML = elements.join('');
}

// Fetch Model Metadata from Backend
async function fetchMetadata() {
    try {
        const response = await fetch(`${API_BASE}/api/metadata`);
        if (!response.ok) throw new Error("Could not retrieve model metadata.");
        
        const data = await response.json();
        if (data.status === 'ready') {
            // Update circular chart
            const accuracyVal = (data.accuracy * 100);
            document.getElementById('metric-chart-accuracy').textContent = `${accuracyVal.toFixed(1)}%`;
            document.getElementById('chart-accuracy-fill').setAttribute('stroke-dasharray', `${accuracyVal.toFixed(1)}, 100`);
            
            // Update stats table
            document.getElementById('insight-precision').innerText = `${(data.precision * 100).toFixed(2)}%`;
            document.getElementById('insight-recall').innerText = `${(data.recall * 100).toFixed(2)}%`;
            document.getElementById('insight-f1').innerText = `${(data.f1_score * 100).toFixed(2)}%`;
            document.getElementById('insight-dataset-size').innerText = `${data.stats.total_samples.toLocaleString()} samples`;
            
            // Render Coefficients lists
            renderCoefficientsList('coef-list-introvert', data.top_features.introvert);
            renderCoefficientsList('coef-list-extrovert', data.top_features.extrovert);
        } else {
            console.log("Model is not trained yet.");
        }
    } catch (error) {
        console.error("Error fetching metadata: ", error);
    }
}

// Render list of top features
function renderCoefficientsList(elementId, features) {
    const listElement = document.getElementById(elementId);
    listElement.innerHTML = '';
    
    // Take top 10 for readability
    const slice = features.slice(0, 10);
    
    slice.forEach(item => {
        const li = document.createElement('li');
        li.className = 'coef-item';
        
        const wordSpan = document.createElement('span');
        wordSpan.className = 'coef-word';
        wordSpan.innerText = item.word;
        
        const valSpan = document.createElement('span');
        valSpan.className = 'coef-val';
        const sign = item.coefficient > 0 ? '+' : '';
        valSpan.innerText = `${sign}${item.coefficient.toFixed(3)}`;
        
        li.appendChild(wordSpan);
        li.appendChild(valSpan);
        listElement.appendChild(li);
    });
}

// Model Retraining API Call
async function triggerRetrain() {
    if (isTraining) return;
    
    const retrainBtn = document.getElementById('btn-retrain');
    retrainBtn.disabled = true;
    
    try {
        const response = await fetch(`${API_BASE}/api/retrain`, { method: 'POST' });
        if (!response.ok) throw new Error("Failed to initialize training pipeline.");
        
        const data = await response.json();
        if (data.status === 'started' || data.status === 'running') {
            setTrainingState(true);
            checkTrainingStatus();
        }
    } catch (error) {
        alert(error.message);
        retrainBtn.disabled = false;
    }
}

// Check training status (Polling)
let pollingInterval = null;

async function checkTrainingStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/training_status`);
        if (!response.ok) return;
        
        const data = await response.json();
        
        if (data.is_training) {
            setTrainingState(true);
            
            // Start polling if not already started
            if (!pollingInterval) {
                pollingInterval = setInterval(checkTrainingStatus, 2000);
            }
        } else {
            if (isTraining) {
                // Was training, now finished
                setTrainingState(false);
                fetchMetadata(); // reload metadata
                alert("Model training completed successfully! Weights reloaded.");
            }
            
            // Stop polling
            if (pollingInterval) {
                clearInterval(pollingInterval);
                pollingInterval = null;
            }
        }
    } catch (error) {
        console.error("Error checking training status: ", error);
    }
}

// UI State toggle for training
function setTrainingState(trainingActive) {
    isTraining = trainingActive;
    
    const retrainBtn = document.getElementById('btn-retrain');
    const statusDiv = document.getElementById('retrain-status');
    
    if (trainingActive) {
        retrainBtn.disabled = true;
        statusDiv.classList.remove('hidden');
    } else {
        retrainBtn.disabled = false;
        statusDiv.classList.add('hidden');
    }
}
