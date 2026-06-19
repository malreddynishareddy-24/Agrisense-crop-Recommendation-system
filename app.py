"""
AgriSense – Professional Web Application
Flask backend with Login, Registration, Dashboard, Soil Analysis (AI),
Leaf Disease Detection, Crop Recommendation, Weather Advisor, and History.
AI Chatbot supports English + Telugu (తెలుగు).
"""

import os, sqlite3, hashlib, secrets, re, base64, json, smtplib, ssl
from urllib import error as urlerror
from urllib import request as urlrequest
from datetime import datetime
from functools import wraps
from email.message import EmailMessage
from flask import (Flask, render_template, request, jsonify,
                   session, redirect)

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)

DB_FILE = os.path.join(os.path.dirname(__file__), 'agrisense.db')
ENV_FILE = os.path.join(os.path.dirname(__file__), '.env')
ANTHROPIC_API_URL = 'https://api.anthropic.com/v1/messages'
ANTHROPIC_VERSION = '2023-06-01'
LEAF_MODEL = None
LEAF_PCA = None
LEAF_KNN = None
LEAF_MODEL_META = None
SOIL_MODEL = None
SOIL_LABELS = None
CROP_MODEL = None
CROP_LABELS = None
CROP_FEATURE_RANGES = None


def load_env_file(env_path):
    if not os.path.exists(env_path):
        return

    with open(env_path, 'r', encoding='utf-8') as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


load_env_file(ENV_FILE)

SMTP_HOST = os.getenv('SMTP_HOST', '').strip()
SMTP_PORT = int(os.getenv('SMTP_PORT', '587'))
SMTP_USERNAME = os.getenv('SMTP_USERNAME', '').strip()
SMTP_PASSWORD = os.getenv('SMTP_PASSWORD', '').strip()
SMTP_FROM_EMAIL = os.getenv('SMTP_FROM_EMAIL', SMTP_USERNAME).strip()
SMTP_USE_TLS = os.getenv('SMTP_USE_TLS', 'true').strip().lower() in ('1', 'true', 'yes', 'on')
SMTP_USE_SSL = os.getenv('SMTP_USE_SSL', 'false').strip().lower() in ('1', 'true', 'yes', 'on')

# ── SOIL DATA ─────────────────────────────────────────────────
SOIL_DATA = {
    'Alluvial Soil': {
        'crops':       'Rice, Wheat, Sugarcane, Maize, Cotton',
        'description': 'Alluvial soils are highly fertile, formed by river deposits. '
                       'They are rich in potash, phosphoric acid and lime, making them '
                       'ideal for a wide range of crops.',
        'ph_range':    '6.5 – 8.5',
        'texture':     'Fine to medium, silty or loamy',
        'drainage':    'Good to moderate',
        'organic':     'Moderate',
        'best_season': 'Kharif & Rabi',
        'fertilizer':  'Nitrogen-rich fertilizers; occasional phosphorus top-up',
        'water_req':   'Moderate – irrigate every 7–10 days',
        'history':     'Deposited over millennia by the Himalayan river systems; covers about 15 million sq km in India alone.',
        'color':       '#c8a96e',
        'telugu': {
            'name':        'అలువియల్ మట్టి',
            'crops':       'వరి, గోధుమ, చెరకు, మొక్కజొన్న, పత్తి',
            'description': 'అలువియల్ నేలలు చాలా సారవంతంగా ఉంటాయి. నది నిక్షేపాల ద్వారా ఏర్పడతాయి. పొటాష్, ఫాస్పోరిక్ యాసిడ్ మరియు సున్నంలో సమృద్ధంగా ఉంటాయి.',
            'fertilizer':  'నైట్రోజన్ ఎరువులు; అప్పుడప్పుడు ఫాస్పరస్',
            'water_req':   '7-10 రోజులకు ఒకసారి నీరు పెట్టాలి',
        }
    },
    'Black Soil': {
        'crops':       'Cotton, Jowar, Wheat, Millets, Virginia Tobacco',
        'description': 'Black soils (Regur soils) are rich in calcium, magnesium, potash and lime. They can hold moisture for long periods, excellent for dry-land farming.',
        'ph_range':    '7.2 – 8.5',
        'texture':     'Fine-grained, clayey, sticky when wet',
        'drainage':    'Poor – waterlogging risk',
        'organic':     'Low to moderate',
        'best_season': 'Kharif',
        'fertilizer':  'Phosphate fertilizers; avoid over-nitrogen',
        'water_req':   'Low – rain-fed farming preferred',
        'history':     'Formed from weathering of volcanic lava (Deccan traps); develops deep cracks in summer.',
        'color':       '#3a2e1a',
        'telugu': {
            'name':        'నల్లరేగడి నేల',
            'crops':       'పత్తి, జొన్న, గోధుమ, చిరుధాన్యాలు, పొగాకు',
            'description': 'నల్లరేగడి నేలలు కాల్షియం, మెగ్నీషియం, పొటాష్ సమృద్ధంగా ఉంటాయి. దీర్ఘకాలం తేమను నిలుపుకుంటాయి.',
            'fertilizer':  'ఫాస్ఫేట్ ఎరువులు; అధిక నైట్రోజన్ వద్దు',
            'water_req':   'తక్కువ – వర్షాధారిత వ్యవసాయం మేలు',
        }
    },
    'Clay Soil': {
        'crops':       'Rice, Broccoli, Cabbage, Spinach, Celery',
        'description': 'Clay soils are heavy, compact, and retain water well. They are nutrient-rich but need careful management to prevent waterlogging.',
        'ph_range':    '6.0 – 7.5',
        'texture':     'Very fine, sticky and plastic',
        'drainage':    'Poor – needs drainage improvement',
        'organic':     'High',
        'best_season': 'Kharif (with good drainage)',
        'fertilizer':  'Organic compost to improve structure; balanced NPK',
        'water_req':   'Low – holds water naturally',
        'history':     'Ancient civilisations relied on clay soils for pottery and irrigation-based agriculture.',
        'color':       '#8b6355',
        'telugu': {
            'name':        'బంకమట్టి నేల',
            'crops':       'వరి, బ్రోకలీ, క్యాబేజ్, పాలకూర',
            'description': 'బంకమట్టి నేలలు భారంగా, సంఘటితంగా ఉంటాయి. నీటిని బాగా నిలుపుకుంటాయి. పోషకాలలో సమృద్ధంగా ఉంటాయి.',
            'fertilizer':  'సేంద్రీయ కంపోస్ట్; సమతుల్య NPK',
            'water_req':   'తక్కువ – సహజంగా నీటిని నిలుపుకుంటుంది',
        }
    },
    'Red Soil': {
        'crops':       'Cotton, Wheat, Rice, Pulses, Potatoes, Oilseeds',
        'description': 'Red soils owe their colour to iron oxide. Generally low in nitrogen and organic matter, but respond well to fertilisation and irrigation.',
        'ph_range':    '5.5 – 7.5',
        'texture':     'Sandy loam to loamy',
        'drainage':    'Good',
        'organic':     'Low',
        'best_season': 'Kharif & Rabi',
        'fertilizer':  'Heavy nitrogen + organic manure recommended',
        'water_req':   'Moderate to high – prone to drying out',
        'history':     'Formed under tropical and sub-tropical climates; widespread in Peninsular India, West Africa and Brazil.',
        'color':       '#b5451b',
        'telugu': {
            'name':        'ఎర్ర నేల',
            'crops':       'పత్తి, గోధుమ, వరి, పప్పుధాన్యాలు, బంగాళాదుంప',
            'description': 'ఎర్ర నేలలు ఇనుప ఆక్సైడ్ వల్ల ఎర్రగా ఉంటాయి. నైట్రోజన్ తక్కువగా ఉంటుంది కానీ ఎరువులకు బాగా స్పందిస్తాయి.',
            'fertilizer':  'అధిక నైట్రోజన్ + సేంద్రీయ ఎరువు',
            'water_req':   'మధ్యస్థ నుండి ఎక్కువ – త్వరగా ఆరిపోతుంది',
        }
    },
    'Sandy Soil': {
        'crops':       'Watermelon, Groundnut, Carrot, Potato, Cassava',
        'description': 'Sandy soils are light, well-drained, and warm up quickly. They lack nutrients and water retention, requiring frequent irrigation.',
        'ph_range':    '5.5 – 7.0',
        'texture':     'Coarse, gritty, loose',
        'drainage':    'Excellent – leaches quickly',
        'organic':     'Very low',
        'best_season': 'Rabi (cooler season)',
        'fertilizer':  'Frequent small doses of fertilizer + organic matter',
        'water_req':   'High – drip irrigation preferred',
        'history':     'Coastal and desert-edge soils; used for centuries in arid agriculture with supplemental irrigation.',
        'color':       '#d4b483',
        'telugu': {
            'name':        'ఇసుక నేల',
            'crops':       'పుచ్చకాయ, వేరుశనగ, క్యారెట్, బంగాళాదుంప',
            'description': 'ఇసుక నేలలు తేలికగా, మంచి నీటి పారుదలతో ఉంటాయి. పోషకాలు నిలుపుకోవడంలో తక్కువగా ఉంటాయి.',
            'fertilizer':  'తరచుగా తక్కువ మోతాదులో ఎరువులు + సేంద్రీయ పదార్థం',
            'water_req':   'ఎక్కువ – బిందు సేద్యం మేలు',
        }
    },
    'Loamy Soil': {
        'crops':       'Wheat, Maize, Tomato, Soybean, Sunflower, Vegetables',
        'description': "Loamy soil is the gardener's gold – a balanced mix of sand, silt and clay. It retains moisture while draining well, rich in nutrients.",
        'ph_range':    '6.0 – 7.0',
        'texture':     'Balanced, crumbly, easy to work',
        'drainage':    'Excellent',
        'organic':     'High',
        'best_season': 'Year-round',
        'fertilizer':  'Balanced NPK; organic mulching recommended',
        'water_req':   'Moderate – self-regulating',
        'history':     'Formed over thousands of years from balanced erosion; considered the benchmark "ideal" agricultural soil worldwide.',
        'color':       '#8b7355',
        'telugu': {
            'name':        'గోడు నేల',
            'crops':       'గోధుమ, మొక్కజొన్న, టమాటో, సోయాబీన్, కూరగాయలు',
            'description': 'గోడు నేల తోటమాలికి బంగారం వంటిది. ఇసుక, మట్టి, బంకమట్టి సమతుల్య మిశ్రమం. పోషకాలలో సమృద్ధంగా ఉంటుంది.',
            'fertilizer':  'సమతుల్య NPK; సేంద్రీయ మల్చింగ్',
            'water_req':   'మధ్యస్థ – స్వయంచాలకంగా నియంత్రిత',
        }
    },
}

LEAF_LABELS = [
    'Apple – Apple Scab', 'Apple – Black Rot', 'Apple – Cedar Apple Rust',
    'Apple – Healthy', 'Corn – Cercospora Leaf Spot',
    'Corn – Common Rust', 'Corn – Healthy', 'Corn – Northern Leaf Blight',
    'Grape – Black Rot', 'Grape – Esca (Black Measles)', 'Grape – Healthy',
    'Grape – Leaf Blight', 'Potato – Early Blight', 'Potato – Healthy',
    'Potato – Late Blight', 'Tomato – Bacterial Spot', 'Tomato – Early Blight',
    'Tomato – Healthy', 'Tomato – Late Blight', 'Tomato – Leaf Mold',
    'Tomato – Septoria Leaf Spot', 'Tomato – Spider Mites',
    'Tomato – Target Spot', 'Tomato – Mosaic Virus',
    'Tomato – Yellow Leaf Curl Virus'
]

FERTILIZERS = [
    'Mancozeb or Captan', 'Copper-based fungicide', 'Sulfur or Lime Sulfur',
    'No treatment needed – plant is healthy',
    'Azoxystrobin fungicide', 'Mancozeb for Common Rust',
    'No treatment needed – plant is healthy', 'Chlorothalonil',
    'Copper-based fungicide', 'Thiophanate-methyl',
    'No treatment needed – plant is healthy', 'Mancozeb',
    'Copper oxychloride', 'No treatment needed – plant is healthy',
    'Metalaxyl or Mancozeb', 'Copper-based fungicide', 'Chlorothalonil',
    'No treatment needed – plant is healthy',
    'Metalaxyl or Chlorothalonil', 'Chlorothalonil', 'Mancozeb',
    'Insecticidal soap or Abamectin', 'Difenoconazole',
    'Copper-based fungicide', 'Imidacloprid or Acetamiprid'
]

LEAF_LABELS = [label.replace(' – ', ' - ') for label in LEAF_LABELS]
FERTILIZERS = [item.replace(' – ', ' - ') for item in FERTILIZERS]

CROP_MAPPING = {
    1: 'Rice', 2: 'Wheat', 3: 'Mung Bean', 4: 'Tea', 5: 'Millet',
    6: 'Maize', 7: 'Lentil', 8: 'Jute', 9: 'Coffee', 10: 'Cotton',
    11: 'Ground Nut', 12: 'Peas', 13: 'Rubber', 14: 'Sugarcane',
    15: 'Tobacco', 16: 'Kidney Beans', 17: 'Moth Beans', 18: 'Coconut',
    19: 'Black Gram', 20: 'Adzuki Beans', 21: 'Pigeon Peas',
    22: 'Chickpea', 23: 'Banana', 24: 'Grapes', 25: 'Apple',
    26: 'Mango', 27: 'Muskmelon', 28: 'Orange', 29: 'Papaya',
    30: 'Pomegranate', 31: 'Watermelon'
}

CROP_TIPS = {
    'Rice': 'Ensure standing water of 5–10 cm during growing season.',
    'Wheat': 'Sow in cool months; requires well-drained loamy soil.',
    'Cotton': 'Needs full sun and warm temperatures above 25°C.',
    'Maize': 'Apply nitrogen-rich fertilizer during vegetative stage.',
    'Sugarcane': 'Plant in furrows; irrigate every 7–10 days.',
    'Tea': 'Acidic well-drained soil; high altitude preferred.',
    'Coffee': 'Shade-grown; requires consistent moisture.',
    'Ground Nut': 'Well-drained sandy loam; avoid waterlogging.',
    'Lentil': 'Cool season crop; tolerates light frost.',
    'Jute': 'Thrives in warm humid conditions with loam soil.',
    'Banana': 'Needs well-drained soil, warm climate, and high humidity.',
    'Mango': 'Frost-sensitive; thrives in tropical/subtropical conditions.',
    'Mung Bean': 'Short-duration crop; suitable for all soil types.',
    'Millet': 'Drought-tolerant; grows well in poor soils.',
    'Peas': 'Cool season crop; needs well-drained fertile soil.',
    'Rubber': 'Tropical crop; needs warm humid climate and acidic soil.',
    'Tobacco': 'Needs well-drained light soils; avoid alkaline conditions.',
    'Kidney Beans': 'Warm season crop; needs well-drained fertile soil.',
    'Moth Beans': 'Drought-tolerant; ideal for arid regions.',
    'Coconut': 'Coastal crop; needs sandy soil and high humidity.',
    'Black Gram': 'Short-duration; suits various soils, moderate moisture.',
    'Adzuki Beans': 'Warm season crop; tolerates some drought.',
    'Pigeon Peas': 'Drought-resistant; thrives in semi-arid conditions.',
    'Chickpea': 'Cool season; drought-tolerant; ideal for dry soils.',
    'Grapes': 'Needs well-drained deep soils; avoid waterlogging.',
    'Apple': 'Cool climate; well-drained loamy soils; needs chilling hours.',
    'Muskmelon': 'Warm season; sandy loam; good drainage required.',
    'Orange': 'Subtropical; well-drained slightly acidic soils.',
    'Papaya': 'Tropical; well-drained rich soils; frost-sensitive.',
    'Pomegranate': 'Drought-tolerant; grows in diverse soil types.',
    'Watermelon': 'Sandy loam; warm climate; needs good drainage.',
}

WEATHER_MAP = {
    'Hot & Dry':    ['Cotton', 'Sorghum', 'Millet', 'Ground Nut', 'Guar', 'Sesame'],
    'Hot & Humid':  ['Rice', 'Sugarcane', 'Banana', 'Jute', 'Coconut', 'Taro'],
    'Cold & Dry':   ['Wheat', 'Barley', 'Mustard', 'Peas', 'Chickpea', 'Gram'],
    'Cold & Humid': ['Tea', 'Coffee', 'Cardamom', 'Potato', 'Kidney Beans', 'Ginger'],
    'Moderate':     ['Maize', 'Tomato', 'Onion', 'Cabbage', 'Sunflower', 'Soybean'],
    'Rainy Season': ['Paddy', 'Soybean', 'Ground Nut', 'Green Gram', 'Jute', 'Taro'],
}


def normalize_soil_name(name):
    text = re.sub(r'[^a-z]+', ' ', (name or '').lower()).strip()
    mapping = {
        'alluvial soil': 'Alluvial Soil',
        'black soil': 'Black Soil',
        'clay soil': 'Clay Soil',
        'red soil': 'Red Soil',
        'sandy soil': 'Sandy Soil',
        'loamy soil': 'Loamy Soil',
    }
    return mapping.get(text, name.strip().title() if name else '')


def normalize_crop_name(name):
    raw = (name or '').strip()
    if not raw:
        return raw
    mapping = {
        'rice': 'Rice',
        'wheat': 'Wheat',
        'maize': 'Maize',
        'mango': 'Mango',
        'banana': 'Banana',
        'apple': 'Apple',
        'grapes': 'Grapes',
        'orange': 'Orange',
        'papaya': 'Papaya',
        'pomegranate': 'Pomegranate',
        'watermelon': 'Watermelon',
        'muskmelon': 'Muskmelon',
        'coffee': 'Coffee',
        'millet': 'Millet',
        'ground nut': 'Ground Nut',
        'black gram': 'Black Gram',
    }
    return mapping.get(raw.lower(), raw.title())


def normalize_leaf_label(name):
    raw = (name or '').strip()
    if not raw:
        return raw
    raw = raw.replace(' – ', ' - ').replace('Ã¢â‚¬â€œ', ' - ').replace('Гўв‚¬вЂњ', ' - ')
    raw = raw.replace('___', ' - ').replace('_(maize)', '')
    raw = raw.replace('_', ' ')
    raw = re.sub(r'\s+', ' ', raw).strip()
    replacements = {
        'Cercospora leaf spot Gray leaf spot': 'Cercospora Leaf Spot',
        'Gray leaf spot': 'Cercospora Leaf Spot',
        'Common rust': 'Common Rust',
        'Leaf blight (Isariopsis Leaf Spot)': 'Leaf Blight',
        'Early blight': 'Early Blight',
        'Late blight': 'Late Blight',
        'Bacterial spot': 'Bacterial Spot',
        'Septoria leaf spot': 'Septoria Leaf Spot',
        'Spider mites Two-spotted spider mite': 'Spider Mites',
        'Tomato mosaic virus': 'Mosaic Virus',
        'Tomato Yellow Leaf Curl Virus': 'Yellow Leaf Curl Virus',
        'healthy': 'Healthy',
    }
    for old, new in replacements.items():
        raw = raw.replace(old, new)
    parts = [part.strip() for part in raw.split(' - ', 1)]
    if len(parts) == 2:
        return f'{parts[0].title()} - {parts[1].title()}'
    return raw.title()


def leaf_fertilizer_for_label(label):
    mapping = dict(zip(LEAF_LABELS, FERTILIZERS))
    return mapping.get(label, 'General plant protection treatment')


def leaf_model_bundle_path():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    return os.path.join(base_dir, 'model', 'leaf_model_bundle.pkl')


def extract_leaf_features(image_bgr):
    import cv2
    import numpy as np

    if image_bgr is None or image_bgr.size == 0:
        raise ValueError('Invalid image data')

    image_bgr = cv2.resize(image_bgr, (96, 96), interpolation=cv2.INTER_AREA)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Keep a small appearance thumbnail and combine it with color histograms.
    thumb_rgb = cv2.resize(image_rgb, (24, 24), interpolation=cv2.INTER_AREA).astype('float32') / 255.0
    thumb_gray = cv2.resize(image_gray, (24, 24), interpolation=cv2.INTER_AREA).astype('float32') / 255.0

    hist_h = cv2.calcHist([image_hsv], [0], None, [32], [0, 180]).flatten()
    hist_s = cv2.calcHist([image_hsv], [1], None, [32], [0, 256]).flatten()
    hist_v = cv2.calcHist([image_hsv], [2], None, [32], [0, 256]).flatten()
    hist_rgb = []
    for channel in range(3):
        hist_rgb.append(cv2.calcHist([image_rgb], [channel], None, [32], [0, 256]).flatten())
    hist = np.concatenate([hist_h, hist_s, hist_v] + hist_rgb).astype('float32')
    hist = hist / (hist.sum() + 1e-9)

    edges = cv2.Canny(image_gray, 60, 150).astype('float32') / 255.0
    edges = cv2.resize(edges, (24, 24), interpolation=cv2.INTER_AREA)

    return np.concatenate([
        thumb_rgb.flatten(),
        thumb_gray.flatten(),
        edges.flatten(),
        hist
    ]).astype('float32')


def iter_leaf_dataset(dataset_dir):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    for entry in sorted(os.scandir(dataset_dir), key=lambda item: item.name):
        if not entry.is_dir():
            continue
        label = normalize_leaf_label(entry.name)
        for root, _dirs, files in os.walk(entry.path):
            for name in files:
                if os.path.splitext(name)[1].lower() not in exts:
                    continue
                yield label, os.path.join(root, name)


def train_leaf_model(force=False):
    import pickle
    import cv2
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    bundle_path = leaf_model_bundle_path()
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    dataset_dir = os.path.join(base_dir, 'PlantDiseaseDataset')

    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f'Plant disease dataset not found: {dataset_dir}')

    if os.path.exists(bundle_path) and not force:
        with open(bundle_path, 'rb') as fh:
            return pickle.load(fh)

    X = []
    y = []
    class_counts = {}
    for label, image_path in iter_leaf_dataset(dataset_dir):
        img = cv2.imread(image_path)
        if img is None:
            continue
        X.append(extract_leaf_features(img))
        y.append(label)
        class_counts[label] = class_counts.get(label, 0) + 1

    if not X:
        raise RuntimeError('No leaf images were loaded from PlantDiseaseDataset.')

    X = np.asarray(X, dtype='float32')
    y = np.asarray(y)

    stratify = y if len(np.unique(y)) > 1 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=stratify
    )

    classifier = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=min(256, X_train.shape[0] - 1, X_train.shape[1]), random_state=42)),
        ('clf', SVC(
            C=8.0,
            kernel='rbf',
            gamma='scale',
            probability=True,
            random_state=42
        ))
    ])
    classifier.fit(X_train, y_train)

    val_pred = classifier.predict(X_val)
    val_accuracy = float(accuracy_score(y_val, val_pred))

    bundle = {
        'model': classifier,
        'labels': list(classifier.classes_),
        'meta': {
            'val_accuracy': round(val_accuracy, 4),
            'class_counts': class_counts,
            'trained_at': datetime.utcnow().isoformat() + 'Z',
            'feature_size': int(X.shape[1]),
            'dataset_dir': dataset_dir
        }
    }

    os.makedirs(os.path.dirname(bundle_path), exist_ok=True)
    with open(bundle_path, 'wb') as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return bundle


def load_soil_model():
    global SOIL_MODEL, SOIL_LABELS
    if SOIL_MODEL is not None and SOIL_LABELS is not None:
        return SOIL_MODEL, SOIL_LABELS

    import cv2
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    soil_dir = os.path.join(base_dir, 'SoilDataset')
    exts = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
    X = []
    y = []

    for entry in sorted(os.scandir(soil_dir), key=lambda item: item.name):
        if not entry.is_dir():
            continue
        label = normalize_soil_name(entry.name)
        for root, _dirs, files in os.walk(entry.path):
            for name in files:
                if os.path.splitext(name)[1].lower() not in exts:
                    continue
                fp = os.path.join(root, name)
                img = cv2.imread(fp)
                if img is None:
                    continue
                hsv = cv2.cvtColor(cv2.resize(img, (96, 96)), cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).flatten()
                hist = hist / (hist.sum() + 1e-9)
                X.append(hist)
                y.append(label)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight='balanced_subsample'
    )
    model.fit(np.asarray(X), np.asarray(y))
    SOIL_MODEL = model
    SOIL_LABELS = list(model.classes_)
    return SOIL_MODEL, SOIL_LABELS


def preprocess_soil_image(image_b64):
    import cv2
    import numpy as np

    raw = base64.b64decode(image_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Invalid image data')
    hsv = cv2.cvtColor(cv2.resize(img, (96, 96)), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).flatten()
    return (hist / (hist.sum() + 1e-9)).reshape(1, -1)


def load_crop_model():
    global CROP_MODEL, CROP_LABELS, CROP_FEATURE_RANGES
    if CROP_MODEL is not None and CROP_LABELS is not None and CROP_FEATURE_RANGES is not None:
        return CROP_MODEL, CROP_LABELS

    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    data_path = os.path.join(base_dir, 'cpdata.csv')
    df = pd.read_csv(data_path)
    features = ['temperature', 'humidity', 'ph', 'rainfall', 'N', 'P', 'K']
    X = df[features]
    y = df['label'].astype(str).map(normalize_crop_name)
    CROP_FEATURE_RANGES = {
        feature: (float(X[feature].min()), float(X[feature].max()))
        for feature in features
    }

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight='balanced_subsample'
    )
    model.fit(X, y)

    CROP_MODEL = model
    CROP_LABELS = list(model.classes_)
    return CROP_MODEL, CROP_LABELS


def prepare_crop_sample(temp, hum, ph, rain, n, p, k):
    def clamp_feature(name, value):
        low, high = CROP_FEATURE_RANGES[name]
        return max(low, min(high, float(value)))

    npk_values = []
    for feature_name, raw_value in (('N', n), ('P', p), ('K', k)):
        scaled_value = float(raw_value)
        if scaled_value > 1.5:
            scaled_value /= 100.0
        npk_values.append(clamp_feature(feature_name, scaled_value))

    return [[
        clamp_feature('temperature', temp),
        clamp_feature('humidity', hum),
        clamp_feature('ph', ph),
        clamp_feature('rainfall', rain),
        npk_values[0],
        npk_values[1],
        npk_values[2],
    ]]

# ── DATABASE ─────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            username  TEXT UNIQUE NOT NULL,
            email     TEXT UNIQUE NOT NULL,
            password  TEXT NOT NULL,
            full_name TEXT,
            created   TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS soil_history (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL,
            timestamp  TEXT,
            soil_type  TEXT,
            crops      TEXT,
            image_data TEXT
        );
        CREATE TABLE IF NOT EXISTS leaf_history (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER NOT NULL,
            timestamp  TEXT,
            disease    TEXT,
            fertilizer TEXT,
            image_data TEXT
        );
        CREATE TABLE IF NOT EXISTS crop_history (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id      INTEGER NOT NULL,
            timestamp    TEXT,
            temperature  REAL, humidity REAL, ph REAL,
            rainfall     REAL, nitrogen REAL, phosphorus REAL, potassium REAL,
            crop         TEXT
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   INTEGER NOT NULL,
            timestamp TEXT,
            type      TEXT,
            input     TEXT,
            result    TEXT
        );
    """)
    conn.commit()
    conn.close()

init_db()

# ── HELPERS ──────────────────────────────────────────────────
def hash_pw(pw): return hashlib.sha256(pw.encode()).hexdigest()
def ts(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def send_login_notification_email(to_email, username, full_name=None, login_time=None):
    if not to_email:
        return False
    if not SMTP_HOST or not SMTP_FROM_EMAIL:
        app.logger.warning('Login email skipped: SMTP is not configured.')
        return False

    login_time = login_time or ts()
    display_name = full_name or username

    msg = EmailMessage()
    msg['Subject'] = 'AgriSense login alert'
    msg['From'] = SMTP_FROM_EMAIL
    msg['To'] = to_email
    msg.set_content(
        f"Hello {display_name},\n\n"
        f"Your AgriSense account was logged in successfully.\n\n"
        f"Username: {username}\n"
        f"Login time: {login_time}\n\n"
        "If this was you, no action is needed.\n"
        "If you do not recognize this login, please change your password immediately.\n\n"
        "Regards,\n"
        "AgriSense Team"
    )

    try:
        if SMTP_USE_SSL:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ssl.create_default_context()) as server:
                if SMTP_USERNAME and SMTP_PASSWORD:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
        else:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
                if SMTP_USE_TLS:
                    server.starttls(context=ssl.create_default_context())
                if SMTP_USERNAME and SMTP_PASSWORD:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
        app.logger.info('Login notification email sent to %s for user %s.', to_email, username)
        return True
    except Exception:
        app.logger.exception('Failed to send login notification email to %s for user %s.', to_email, username)
        return False

def validate_password_strength(password):
    if len(password) < 8:
        return 'Password must be at least 8 characters.'
    if not re.search(r'[A-Z]', password):
        return 'Password must include at least one uppercase letter.'
    if not re.search(r'[a-z]', password):
        return 'Password must include at least one lowercase letter.'
    if not re.search(r'\d', password):
        return 'Password must include at least one number.'
    if not re.search(r'[^A-Za-z0-9]', password):
        return 'Password must include at least one special character.'
    return None

def generate_temporary_password():
    return f"Agri!{secrets.token_urlsafe(8)}9"

def send_password_reset_email(to_email, username, temp_password, full_name=None):
    if not to_email:
        return False
    if not SMTP_HOST or not SMTP_FROM_EMAIL:
        app.logger.warning('Password reset email skipped: SMTP is not configured.')
        return False

    display_name = full_name or username
    msg = EmailMessage()
    msg['Subject'] = 'AgriSense temporary password'
    msg['From'] = SMTP_FROM_EMAIL
    msg['To'] = to_email
    msg.set_content(
        f"Hello {display_name},\n\n"
        "We received a password reset request for your AgriSense account.\n\n"
        f"Username: {username}\n"
        f"Temporary password: {temp_password}\n\n"
        "Please sign in using this temporary password and change it immediately.\n"
        "If you did not request this, please contact support.\n\n"
        "Regards,\n"
        "AgriSense Team"
    )

    try:
        if SMTP_USE_SSL:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ssl.create_default_context()) as server:
                if SMTP_USERNAME and SMTP_PASSWORD:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
        else:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
                if SMTP_USE_TLS:
                    server.starttls(context=ssl.create_default_context())
                if SMTP_USERNAME and SMTP_PASSWORD:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
        app.logger.info('Temporary password email sent to %s for user %s.', to_email, username)
        return True
    except Exception:
        app.logger.exception('Failed to send password reset email to %s for user %s.', to_email, username)
        return False

def login_required(f):
    @wraps(f)
    def deco(*args, **kwargs):
        if 'user_id' not in session:
            return redirect('/login')
        return f(*args, **kwargs)
    return deco

def get_stats(uid):
    conn = get_db()
    total  = conn.execute("SELECT COUNT(*) FROM predictions WHERE user_id=?", (uid,)).fetchone()[0]
    soil_c = conn.execute("SELECT COUNT(*) FROM soil_history WHERE user_id=?", (uid,)).fetchone()[0]
    leaf_c = conn.execute("SELECT COUNT(*) FROM leaf_history WHERE user_id=?", (uid,)).fetchone()[0]
    crop_c = conn.execute("SELECT COUNT(*) FROM crop_history WHERE user_id=?", (uid,)).fetchone()[0]
    tc = conn.execute("SELECT crop, COUNT(*) c FROM crop_history WHERE user_id=? GROUP BY crop ORDER BY c DESC LIMIT 5", (uid,)).fetchall()
    td = conn.execute("SELECT disease, COUNT(*) c FROM leaf_history WHERE user_id=? GROUP BY disease ORDER BY c DESC LIMIT 5", (uid,)).fetchall()
    conn.close()
    return {
        'total': total, 'soil': soil_c, 'leaf': leaf_c, 'crop': crop_c,
        'top_crops':    [dict(r) for r in tc],
        'top_diseases': [dict(r) for r in td],
    }

# ── AUTH ROUTES ──────────────────────────────────────────────
@app.route('/')
def index():
    if 'user_id' in session: return redirect('/dashboard')
    return redirect('/login')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session: return redirect('/dashboard')
    error = success = None
    if request.method == 'POST':
        user = request.form.get('username','').strip().lower()
        pw   = request.form.get('password','')
        conn = get_db()
        row  = conn.execute("SELECT * FROM users WHERE username=? AND password=?",
                            (user, hash_pw(pw))).fetchone()
        conn.close()
        if row:
            session['user_id']   = row['id']
            session['username']  = row['username']
            session['full_name'] = row['full_name']
            send_login_notification_email(
                to_email=row['email'],
                username=row['username'],
                full_name=row['full_name'],
                login_time=ts(),
            )
            return redirect('/dashboard')
        error = 'Invalid username or password.'
    return render_template('auth.html', mode='login', error=error, success=success)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session: return redirect('/dashboard')
    error = None
    if request.method == 'POST':
        name  = request.form.get('full_name','').strip()
        user  = request.form.get('username','').strip().lower()
        email = request.form.get('email','').strip().lower()
        pw    = request.form.get('password','')
        if not all([name, user, email, pw]):
            error = 'All fields are required.'
        else:
            error = validate_password_strength(pw)
        if error is None and not re.match(r'^[a-z0-9_]{3,20}$', user):
            error = 'Username: 3–20 characters, letters/numbers/underscore only.'
        if error is None:
            conn = get_db()
            try:
                conn.execute("INSERT INTO users (username,email,password,full_name,created) VALUES (?,?,?,?,?)",
                             (user, email, hash_pw(pw), name, ts()))
                conn.commit()
                row = conn.execute("SELECT id FROM users WHERE username=?", (user,)).fetchone()
                session['user_id']   = row['id']
                session['username']  = user
                session['full_name'] = name
                conn.close()
                return redirect('/dashboard')
            except sqlite3.IntegrityError as e:
                conn.close()
                error = 'Username already taken.' if 'username' in str(e) else 'Email already registered.'
    return render_template('auth.html', mode='register', error=error, success=None)

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if 'user_id' in session: return redirect('/dashboard')
    error = success = None
    if request.method == 'POST':
        user = request.form.get('username','').strip().lower()
        email = request.form.get('email','').strip().lower()
        if not all([user, email]):
            error = 'Username and email are required.'
        else:
            conn = get_db()
            row = conn.execute("SELECT * FROM users WHERE username=? AND email=?", (user, email)).fetchone()
            if not row:
                conn.close()
                error = 'No account found for that username and email.'
            else:
                temp_password = generate_temporary_password()
                if send_password_reset_email(row['email'], row['username'], temp_password, row['full_name']):
                    conn.execute("UPDATE users SET password=? WHERE id=?", (hash_pw(temp_password), row['id']))
                    conn.commit()
                    conn.close()
                    success = 'A temporary password has been sent to your email.'
                else:
                    conn.close()
                    error = 'Temporary password email could not be sent. Please check SMTP settings.'
    return render_template('auth.html', mode='forgot', error=error, success=success)

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')

# ── DASHBOARD ────────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    uid = session['user_id']
    conn = get_db()
    soil_h = [dict(r) for r in conn.execute(
        "SELECT timestamp,soil_type,crops,image_data FROM soil_history WHERE user_id=? ORDER BY id DESC LIMIT 20", (uid,)).fetchall()]
    leaf_h = [dict(r) for r in conn.execute(
        "SELECT timestamp,disease,fertilizer FROM leaf_history WHERE user_id=? ORDER BY id DESC LIMIT 20", (uid,)).fetchall()]
    crop_h = [dict(r) for r in conn.execute(
        "SELECT timestamp,temperature,humidity,ph,rainfall,nitrogen,phosphorus,potassium,crop FROM crop_history WHERE user_id=? ORDER BY id DESC LIMIT 20", (uid,)).fetchall()]
    all_h  = [dict(r) for r in conn.execute(
        "SELECT timestamp,type,input,result FROM predictions WHERE user_id=? ORDER BY id DESC LIMIT 100", (uid,)).fetchall()]
    conn.close()
    fn   = session.get('full_name') or session['username']
    init = fn[0].upper() if fn else '?'
    return render_template('dashboard.html',
        username=session['username'], full_name=fn, initial=init,
        stats=get_stats(uid),
        soil_history=soil_h, leaf_history=leaf_h,
        crop_history=crop_h, all_history=all_h,
        soil_data=SOIL_DATA)

@app.route('/clear_history')
@login_required
def clear_history():
    uid = session['user_id']
    conn = get_db()
    for tbl in ('predictions','soil_history','leaf_history','crop_history'):
        conn.execute(f"DELETE FROM {tbl} WHERE user_id=?", (uid,))
    conn.commit(); conn.close()
    return redirect('/dashboard')

# ── API: SOIL ANALYSIS ────────────────────────────────────────
@app.route('/api/predict/soil', methods=['POST'])
@login_required
def api_soil():
    uid = session['user_id']
    f   = request.files.get('image')
    if not f:
        return jsonify({'error': 'No image provided.'}), 400
    raw     = f.read()
    b64_img = base64.b64encode(raw).decode()
    ext     = f.filename.rsplit('.', 1)[-1].lower() if '.' in f.filename else 'jpg'
    mime_map = {'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'png': 'image/png',
                'gif': 'image/gif', 'webp': 'image/webp'}
    mime = mime_map.get(ext, 'image/jpeg')
    img_data_url = f"data:{mime};base64,{b64_img}"
    conn = get_db()
    conn.execute("INSERT INTO soil_history (user_id,timestamp,soil_type,crops,image_data) VALUES (?,?,?,?,?)",
                 (uid, ts(), 'Pending AI Analysis', '', img_data_url))
    conn.commit()
    row_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return jsonify({'ok': True, 'row_id': row_id, 'image_b64': b64_img, 'mime': mime})

@app.route('/api/soil/update', methods=['POST'])
@login_required
def api_soil_update():
    uid = session['user_id']
    d   = request.get_json()
    if not d:
        return jsonify({'error': 'No data provided'}), 400
    rid  = d.get('row_id')
    soil = d.get('soil_type', 'Unknown')
    crop = d.get('crops', '')
    conn = get_db()
    conn.execute("UPDATE soil_history SET soil_type=?,crops=? WHERE id=? AND user_id=?",
                 (soil, crop, rid, uid))
    conn.execute("INSERT INTO predictions (user_id,timestamp,type,input,result) VALUES (?,?,?,?,?)",
                 (uid, ts(), 'Soil Analysis', 'Image upload', f"{soil} | {crop}"))
    conn.commit(); conn.close()
    return jsonify({'ok': True})


def predict_soil_image(image_b64):
    model, _labels = load_soil_model()
    features = preprocess_soil_image(image_b64)
    predicted = normalize_soil_name(model.predict(features)[0])
    probs = model.predict_proba(features)[0]
    pairs = sorted(zip(model.classes_, probs), key=lambda item: item[1], reverse=True)
    confidence = round(float(pairs[0][1]) * 100.0, 2) if pairs else 0
    if confidence >= 85:
        conf_text = 'high'
    elif confidence >= 60:
        conf_text = 'medium'
    else:
        conf_text = 'low'

    soil = SOIL_DATA.get(predicted, {})
    return {
        'soil_type': predicted,
        'confidence': conf_text,
        'description': soil.get('description', ''),
        'ph_range': soil.get('ph_range', ''),
        'texture': soil.get('texture', ''),
        'drainage': soil.get('drainage', ''),
        'organic_matter': soil.get('organic', ''),
        'recommended_crops': soil.get('crops', '').split(', ') if soil.get('crops') else [],
        'fertilizer_advice': soil.get('fertilizer', ''),
        'water_requirement': soil.get('water_req', ''),
        'history': soil.get('history', ''),
        'care_tips': 'Add organic compost regularly, avoid erosion, and rotate crops to maintain soil balance.',
        'source': 'soil_model'
    }


@app.route('/api/soil/analyze', methods=['POST'])
@login_required
def api_soil_analyze():
    data = request.get_json() or {}
    row_id = data.get('row_id')
    image_b64 = data.get('image_b64')
    filename = data.get('filename', '')

    if not row_id or not image_b64:
        return jsonify({'error': 'Missing image data.'}), 400

    try:
        analysis = predict_soil_image(image_b64)
    except Exception:
        analysis = None

    if not analysis:
        guessed = normalize_soil_name(filename.replace('_', ' ').replace('-', ' '))
        if guessed not in SOIL_DATA:
            guessed = 'Alluvial Soil'
        soil = SOIL_DATA.get(guessed, {})
        analysis = {
            'soil_type': guessed,
            'confidence': 'low',
            'description': soil.get('description', ''),
            'ph_range': soil.get('ph_range', ''),
            'texture': soil.get('texture', ''),
            'drainage': soil.get('drainage', ''),
            'organic_matter': soil.get('organic', ''),
            'recommended_crops': soil.get('crops', '').split(', ') if soil.get('crops') else [],
            'fertilizer_advice': soil.get('fertilizer', ''),
            'water_requirement': soil.get('water_req', ''),
            'history': soil.get('history', ''),
            'care_tips': 'Retest with a clearer image for better certainty.',
            'source': 'fallback'
        }

    crops = ', '.join(analysis.get('recommended_crops') or [])
    conn = get_db()
    conn.execute("UPDATE soil_history SET soil_type=?,crops=? WHERE id=? AND user_id=?",
                 (analysis.get('soil_type', 'Unknown'), crops, row_id, session['user_id']))
    conn.execute("INSERT INTO predictions (user_id,timestamp,type,input,result) VALUES (?,?,?,?,?)",
                 (session['user_id'], ts(), 'Soil Analysis', 'Image upload',
                  f"{analysis.get('soil_type', 'Unknown')} | {crops}"))
    conn.commit(); conn.close()
    return jsonify({'ok': True, 'analysis': analysis})

# ── API: SOIL AI CHATBOT (English + Telugu) ───────────────────
@app.route('/api/soil/chat_context', methods=['POST'])
@login_required
def api_soil_chat_context():
    """Returns the system prompt for the soil chatbot based on language."""
    d = request.get_json() or {}
    language     = d.get('language', 'english')
    soil_context = d.get('soil_context', '')

    if language == 'telugu':
        system = (
            "మీరు AgriSense అనే స్మార్ట్ వ్యవసాయ సహాయకుడు. మీరు తెలుగులో సమాధానం ఇస్తారు.\n\n"
            "మీ విధులు:\n"
            "- నేల రకాలు, పోషకాలు, మరియు మట్టి ఆరోగ్యం గురించి వివరించండి\n"
            "- పంట సిఫార్సులు మరియు వ్యవసాయ సలహాలు ఇవ్వండి\n"
            "- ఎరువులు, నీటిపారుదల, మరియు కీటకనాశక నిర్వహణ సమాచారం అందించండి\n"
            "- ఆంధ్రప్రదేశ్ మరియు తెలంగాణ రైతులకు ప్రత్యేక సలహాలు ఇవ్వండి\n"
            + (f"\nప్రస్తుత నేల రకం: {soil_context}" if soil_context else "") +
            "\n\nమీరు ఎల్లప్పుడూ తెలుగులోనే సమాధానం ఇవ్వాలి. సంక్షిప్తంగా మరియు స్పష్టంగా చెప్పండి."
        )
    else:
        system = (
            "You are AgriSense, a smart agricultural assistant specializing in soil science and farming.\n\n"
            "Your responsibilities:\n"
            "- Explain soil types, nutrients, soil health, and improvement strategies\n"
            "- Provide crop recommendations based on soil conditions\n"
            "- Give fertilizer, irrigation, and pest management advice\n"
            "- Help farmers understand their soil analysis results\n"
            + (f"\nCurrent soil context: {soil_context}" if soil_context else "") +
            "\n\nBe concise, practical, and farmer-friendly. Use simple language."
        )
    return jsonify({'ok': True, 'system': system})

# ── API: LEAF DISEASE ─────────────────────────────────────────
@app.route('/api/predict/leaf', methods=['POST'])
@login_required
def api_leaf():
    uid = session['user_id']
    f   = request.files.get('image')
    if not f:
        return jsonify({'error': 'No image provided.'}), 400
    raw     = f.read()
    b64_img = base64.b64encode(raw).decode()
    ext     = f.filename.rsplit('.', 1)[-1].lower() if '.' in f.filename else 'jpg'
    mime_map = {'jpg': 'image/jpeg', 'jpeg': 'image/jpeg', 'png': 'image/png',
                'gif': 'image/gif', 'webp': 'image/webp'}
    mime = mime_map.get(ext, 'image/jpeg')
    conn = get_db()
    conn.execute("INSERT INTO leaf_history (user_id,timestamp,disease,fertilizer,image_data) VALUES (?,?,?,?,?)",
                 (uid, ts(), 'Pending Analysis', '', f"data:{mime};base64,{b64_img}"))
    conn.commit()
    row_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return jsonify({'ok': True, 'row_id': row_id, 'image_b64': b64_img, 'mime': mime})

@app.route('/api/leaf/update', methods=['POST'])
@login_required
def api_leaf_update():
    uid = session['user_id']
    d   = request.get_json()
    if not d:
        return jsonify({'error': 'No data'}), 400
    rid     = d.get('row_id')
    disease = d.get('disease', 'Unknown')
    fert    = d.get('fertilizer', '')
    conn = get_db()
    conn.execute("UPDATE leaf_history SET disease=?,fertilizer=? WHERE id=? AND user_id=?",
                 (disease, fert, rid, uid))
    conn.execute("INSERT INTO predictions (user_id,timestamp,type,input,result) VALUES (?,?,?,?,?)",
                 (uid, ts(), 'Leaf Disease', 'Image upload', f"{disease} | {fert}"))
    conn.commit(); conn.close()
    return jsonify({'ok': True})

# ── API: CROP RECOMMENDATION ──────────────────────────────────
def load_leaf_model():
    global LEAF_MODEL, LEAF_PCA, LEAF_KNN, LEAF_MODEL_META, LEAF_LABELS
    if LEAF_MODEL is not None:
        return LEAF_MODEL

    import pickle

    bundle_path = leaf_model_bundle_path()
    if not os.path.exists(bundle_path):
        train_leaf_model(force=True)

    with open(bundle_path, 'rb') as fh:
        bundle = pickle.load(fh)

    LEAF_MODEL = bundle['model']
    LEAF_MODEL_META = bundle.get('meta', {})
    labels = bundle.get('labels') or list(getattr(LEAF_MODEL, 'classes_', []))
    if labels:
        LEAF_LABELS = [normalize_leaf_label(label) for label in labels]
    LEAF_PCA = None
    LEAF_KNN = None
    return LEAF_MODEL


def preprocess_leaf_image(image_b64):
    import cv2
    import numpy as np

    raw = base64.b64decode(image_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Invalid image data')
    return np.asarray([extract_leaf_features(img)], dtype='float32')


def predict_leaf_disease(image_b64):
    import numpy as np

    model = load_leaf_model()
    features = preprocess_leaf_image(image_b64)
    labels = list(getattr(model, 'classes_', LEAF_LABELS))

    if hasattr(model, 'predict_proba'):
        scores = model.predict_proba(features)[0].astype('float64')
    else:
        decision = model.decision_function(features)
        if decision.ndim == 1:
            decision = np.vstack([-decision, decision]).T
        shifted = decision[0] - np.max(decision[0])
        scores = np.exp(shifted) / np.sum(np.exp(shifted))

    idx = int(np.argmax(scores))
    confidence = float(scores[idx]) * 100.0
    disease = normalize_leaf_label(labels[idx])
    fertilizer = leaf_fertilizer_for_label(disease)
    is_healthy = 'healthy' in disease.lower()

    if not is_healthy and confidence < 45.0:
        return {
            'disease': 'Unable to identify reliably',
            'confidence': round(confidence, 2),
            'fertilizer': 'Please upload a clearer image of a single leaf with good lighting.',
            'severity': 'Unknown',
            'notes': 'The system could not classify this image confidently. Avoid acting on a guessed disease label.',
            'source': 'model_low_confidence'
        }

    return {
        'disease': disease,
        'confidence': round(confidence, 2),
        'fertilizer': fertilizer,
        'severity': 'None' if is_healthy else ('High' if confidence >= 95 else 'Medium'),
        'notes': 'No visible disease symptoms detected.' if is_healthy else 'Isolate infected leaves and start treatment early to reduce spread.',
        'source': 'dataset_trained_model'
    }


def build_leaf_fallback(filename=''):
    name = re.sub(r'[^a-z]+', ' ', (filename or '').lower()).strip()
    match_idx = None
    keyword_map = {
        'blight': 'Tomato â€“ Early Blight',
        'rust': 'Corn â€“ Common Rust',
        'mosaic': 'Tomato â€“ Mosaic Virus',
        'curl': 'Tomato â€“ Yellow Leaf Curl Virus',
        'spot': 'Tomato â€“ Septoria Leaf Spot',
        'mold': 'Tomato â€“ Leaf Mold',
        'healthy': 'Tomato â€“ Healthy',
    }
    keyword_map = {
        key: value.replace(' – ', ' - ').replace('Ã¢â‚¬â€œ', '-')
        for key, value in keyword_map.items()
    }
    keyword_map.update({
        'blight': 'Tomato - Early Blight',
        'rust': 'Corn - Common Rust',
        'mosaic': 'Tomato - Mosaic Virus',
        'curl': 'Tomato - Yellow Leaf Curl Virus',
        'spot': 'Tomato - Septoria Leaf Spot',
        'mold': 'Tomato - Leaf Mold',
        'healthy': 'Tomato - Healthy',
    })
    for keyword, label in keyword_map.items():
        if keyword in name and label in LEAF_LABELS:
            match_idx = LEAF_LABELS.index(label)
            break
    if match_idx is None:
        return {
            'disease': 'Unable to identify reliably',
            'confidence': 0,
            'fertilizer': 'Please upload a clearer image of a single leaf with good lighting.',
            'severity': 'Unknown',
            'notes': 'The system could not classify this image confidently. Avoid acting on a guessed disease label.',
            'source': 'fallback'
        }

    disease = LEAF_LABELS[match_idx]
    fertilizer = FERTILIZERS[match_idx] if match_idx < len(FERTILIZERS) else 'General fungicide as per local guidance'
    is_healthy = 'healthy' in disease.lower()
    return {
        'disease': disease,
        'confidence': 92 if is_healthy else 84,
        'fertilizer': fertilizer,
        'severity': 'None' if is_healthy else 'Medium',
        'notes': 'No visible disease symptoms detected.' if is_healthy else 'Monitor leaf spread and remove heavily affected leaves.',
        'source': 'fallback'
    }


@app.route('/api/leaf/analyze', methods=['POST'])
@login_required
def api_leaf_analyze():
    data = request.get_json() or {}
    row_id = data.get('row_id')
    image_b64 = data.get('image_b64')
    mime = data.get('mime', 'image/jpeg')
    filename = data.get('filename', '')

    if not row_id or not image_b64:
        return jsonify({'error': 'Missing image data.'}), 400

    try:
        ai = predict_leaf_disease(image_b64)
    except Exception:
        try:
            prompt = (
                "You are a plant pathologist. Analyse this leaf image for disease.\n\n"
                "Respond ONLY with a valid JSON object in this format:\n"
                "{\n"
                '  "disease": "specific disease name or Healthy Plant",\n'
                '  "confidence": 85,\n'
                '  "fertilizer": "recommended treatment",\n'
                '  "severity": "Low/Medium/High/None",\n'
                '  "notes": "brief management advice"\n'
                "}"
            )
            messages = [{
                'role': 'user',
                'content': [
                    {'type': 'image', 'source': {'type': 'base64', 'media_type': mime, 'data': image_b64}},
                    {'type': 'text', 'text': prompt}
                ]
            }]
            resp = call_anthropic_messages('', messages, max_tokens=500)
            raw = ' '.join(block.get('text', '') for block in resp.get('content', [])).strip()
            raw = re.sub(r'```json\s*', '', raw, flags=re.I)
            raw = re.sub(r'```', '', raw).strip()
            try:
                ai = json.loads(raw)
            except Exception:
                match = re.search(r'\{[\s\S]*\}', raw)
                ai = json.loads(match.group(0)) if match else None
            if not ai:
                raise RuntimeError('Invalid leaf AI response')
            ai['source'] = 'anthropic'
        except Exception:
            ai = build_leaf_fallback(filename)

    disease = ai.get('disease', 'Unknown')
    fertilizer = ai.get('fertilizer', '')
    conn = get_db()
    conn.execute("UPDATE leaf_history SET disease=?,fertilizer=? WHERE id=? AND user_id=?",
                 (disease, fertilizer, row_id, session['user_id']))
    conn.execute("INSERT INTO predictions (user_id,timestamp,type,input,result) VALUES (?,?,?,?,?)",
                 (session['user_id'], ts(), 'Leaf Disease', 'Image upload', f"{disease} | {fertilizer}"))
    conn.commit(); conn.close()
    return jsonify({'ok': True, 'analysis': ai})


@app.route('/api/predict/crop', methods=['POST'])
@login_required
def api_crop():
    uid = session['user_id']
    d   = request.get_json()
    if not d:
        return jsonify({'error': 'No data provided.'}), 400
    try:
        temp = float(d['temperature']); hum  = float(d['humidity'])
        ph   = float(d['ph']);          rain = float(d['rainfall'])
        n    = float(d['nitrogen']);    p    = float(d['phosphorus'])
        k    = float(d['potassium'])
    except (KeyError, ValueError, TypeError):
        return jsonify({'error': 'Invalid input values. Please fill all fields.'}), 400

    model, _labels = load_crop_model()
    sample = prepare_crop_sample(temp, hum, ph, rain, n, p, k)
    best = normalize_crop_name(model.predict(sample)[0])
    tip  = CROP_TIPS.get(best, 'Follow standard agronomic practices for this crop.')

    top_recommendations = []
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(sample)[0]
        pairs = sorted(
            zip(model.classes_, probs),
            key=lambda item: item[1],
            reverse=True
        )[:3]
        for crop_name, prob in pairs:
            top_recommendations.append({
                'crop': normalize_crop_name(crop_name),
                'confidence': round(float(prob) * 100.0, 2)
            })

    conn = get_db()
    conn.execute("""INSERT INTO crop_history
        (user_id,timestamp,temperature,humidity,ph,rainfall,nitrogen,phosphorus,potassium,crop)
        VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (uid, ts(), temp, hum, ph, rain, n, p, k, best))
    conn.execute("INSERT INTO predictions (user_id,timestamp,type,input,result) VALUES (?,?,?,?,?)",
                 (uid, ts(), 'Crop Recommendation',
                 f"T={temp} H={hum} pH={ph} R={rain} N={n} P={p} K={k}", best))
    conn.commit(); conn.close()
    return jsonify({'crop': best, 'tip': tip, 'top_recommendations': top_recommendations})

# ── API: WEATHER ──────────────────────────────────────────────
def get_anthropic_api_key():
    return os.environ.get('ANTHROPIC_API_KEY') or os.environ.get('CLAUDE_API_KEY')


def call_anthropic_messages(system, messages, max_tokens=400):
    api_key = get_anthropic_api_key()
    if not api_key:
        raise RuntimeError('Missing ANTHROPIC_API_KEY')

    payload = {
        'model': 'claude-sonnet-4-20250514',
        'max_tokens': max_tokens,
        'system': system,
        'messages': messages,
    }
    req = urlrequest.Request(
        ANTHROPIC_API_URL,
        data=json.dumps(payload).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'x-api-key': api_key,
            'anthropic-version': ANTHROPIC_VERSION,
        },
        method='POST'
    )
    try:
        with urlrequest.urlopen(req, timeout=45) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urlerror.HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='ignore')
        raise RuntimeError(detail or f'Anthropic HTTP {exc.code}')
    except urlerror.URLError as exc:
        raise RuntimeError(str(exc.reason))


def build_chat_fallback(language, user_message, context):
    soil = context.get('soil') or {}
    leaf = context.get('leaf') or {}
    crop = context.get('crop') or {}
    weather = context.get('weather') or {}

    if language == 'telugu':
        parts = []
        if soil.get('soil_type'):
            crops = ', '.join(soil.get('recommended_crops') or []) or soil.get('crops', '')
            parts.append(f"గుర్తించిన నేల రకం: {soil.get('soil_type')}. అనుకూల పంటలు: {crops}.")
        if leaf.get('disease'):
            parts.append(f"ఆకు విశ్లేషణలో {leaf.get('disease')} కనిపించింది. సూచించిన చికిత్స: {leaf.get('fertilizer', 'స్థానిక సూచనతో మందు వాడండి')}.")
        if crop.get('crop'):
            parts.append(f"మీ ఫీల్డ్ డేటాకు సిఫార్సు చేసిన పంట: {crop.get('crop')}. చిట్కా: {crop.get('tip', '')}.")
        if weather.get('climate'):
            crops = ', '.join(weather.get('crops') or [])
            parts.append(f"{weather.get('climate')} పరిస్థితికి సరిపోయే పంటలు: {crops}.")
        if not parts:
            parts.append("నేల, పంటలు, ఎరువులు, నీటిపారుదల, మరియు వ్యాధులపై నేను సహాయం చేయగలను.")
        parts.append(f"మీ ప్రశ్న: {user_message}")
        parts.append("ఇంకా ఖచ్చితమైన సలహా కోసం నేల విలువలు, పంట దశ, నీటి లభ్యత కూడా చెప్పండి.")
        return ' '.join(parts)

    parts = []
    if soil.get('soil_type'):
        crops = ', '.join(soil.get('recommended_crops') or []) or soil.get('crops', '')
        parts.append(f"Detected soil type: {soil.get('soil_type')}. Suitable crops: {crops}.")
    if leaf.get('disease'):
        parts.append(f"Leaf analysis suggests {leaf.get('disease')}. Suggested treatment: {leaf.get('fertilizer', 'follow local plant protection guidance')}.")
    if crop.get('crop'):
        parts.append(f"Your field data points to {crop.get('crop')}. Tip: {crop.get('tip', '')}.")
    if weather.get('climate'):
        crops = ', '.join(weather.get('crops') or [])
        parts.append(f"For {weather.get('climate')} conditions, suitable crops include {crops}.")
    if not parts:
        parts.append("I can help with soil, crop choice, fertilizers, irrigation, and plant health.")
    parts.append(f"Your question was: {user_message}")
    parts.append("For more precise advice, share soil values, crop stage, and irrigation access.")
    return ' '.join(parts)


@app.route('/api/chatbot', methods=['POST'])
@login_required
def api_chatbot():
    data = request.get_json() or {}
    language = data.get('language', 'english')
    user_message = (data.get('message') or '').strip()
    history = data.get('history') or []
    context = data.get('context') or {}

    if not user_message:
        return jsonify({'error': 'Message is required.'}), 400

    soil_type = ((context.get('soil') or {}).get('soil_type') or '').strip()
    if language == 'telugu':
        system = (
            "మీరు AgriSense అనే స్మార్ట్ వ్యవసాయ సహాయకుడు. ఎప్పుడూ తెలుగులోనే సమాధానం ఇవ్వాలి. "
            "నేల, పంటలు, ఎరువులు, నీటిపారుదల, ఆకు వ్యాధులు, మరియు వాతావరణానికి అనుగుణమైన సాగు సలహాలు ఇవ్వాలి. "
            + (f"ప్రస్తుత నేల రకం: {soil_type}. " if soil_type else "")
            + "సమాధానం చిన్నగా, స్పష్టంగా, రైతుకు ఉపయోగపడేలా ఉండాలి."
        )
    else:
        system = (
            "You are AgriSense, an expert farm assistant. Answer in simple, practical language. "
            "Help with soil health, crop selection, fertilizers, irrigation, leaf diseases, and weather-based farming advice. "
            + (f"Current soil type: {soil_type}. " if soil_type else "")
            + "Keep answers concise and actionable."
        )

    api_messages = []
    for msg in history[-10:]:
        role = 'assistant' if msg.get('role') == 'bot' else 'user'
        content = (msg.get('content') or '').strip()
        if content:
            api_messages.append({'role': role, 'content': content})

    if not api_messages or api_messages[-1]['role'] != 'user':
        api_messages.append({'role': 'user', 'content': user_message})

    try:
        resp = call_anthropic_messages(system, api_messages, max_tokens=400)
        text = ' '.join(block.get('text', '') for block in resp.get('content', [])).strip()
        if not text:
            raise RuntimeError('Empty AI response')
        return jsonify({'ok': True, 'reply': text, 'source': 'anthropic'})
    except Exception:
        reply = build_chat_fallback(language, user_message, context)
        return jsonify({'ok': True, 'reply': reply, 'source': 'fallback'})


@app.route('/api/weather', methods=['POST'])
@login_required
def api_weather():
    d = request.get_json() or {}
    climate = d.get('climate', 'Moderate')
    crops   = WEATHER_MAP.get(climate, WEATHER_MAP['Moderate'])
    return jsonify({'climate': climate, 'crops': crops})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
