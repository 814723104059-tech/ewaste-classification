from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import base64
import io
from PIL import Image
import cv2
import numpy as np
from collections import Counter
import math
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

# Simple user database (in production, use proper database)
# Allow any username/password combination for demo purposes
users = {}

# E-waste vs Non-e-waste classifier with comprehensive dataset
class EWasteClassifier:
    def __init__(self):
        # Comprehensive training data for e-waste vs non-e-waste
        self.ewaste_data = [
            # Computer Components
            "motherboard", "cpu", "processor", "gpu", "graphics card", "ram", "memory", "hard drive", "hdd", "ssd", 
            "solid state drive", "power supply", "psu", "cooling fan", "heat sink", "cpu cooler",
            
            # Computers & Laptops
            "laptop", "notebook", "desktop computer", "pc", "macbook", "imac", "chromebook", "netbook",
            "gaming laptop", "workstation", "server", "mini pc", "all-in-one computer",
            
            # Mobile Devices
            "smartphone", "iphone", "android phone", "mobile phone", "cell phone", "tablet", "ipad", 
            "android tablet", "kindle", "ereader", "smartwatch", "fitness tracker",
            
            # Peripherals
            "monitor", "display", "screen", "keyboard", "mouse", "trackpad", "webcam", "microphone",
            "speakers", "headphones", "earphones", "bluetooth speaker", "usb hub", "external drive",
            
            # Office Equipment
            "printer", "scanner", "copier", "fax machine", "projector", "router", "modem", "switch",
            "access point", "network equipment", "cable modem", "wireless router",
            
            # Electronics
            "camera", "digital camera", "dslr", "video camera", "camcorder", "drone", "gps device",
            "calculator", "electronic dictionary", "portable dvd player", "cd player", "mp3 player",
            
            # Power & Cables
            "battery", "lithium battery", "lead acid battery", "charger", "power adapter", "cable",
            "usb cable", "hdmi cable", "power cord", "extension cord", "surge protector",
            
            # Gaming & Entertainment
            "gaming console", "playstation", "xbox", "nintendo", "gameboy", "pda", "handheld console",
            "vr headset", "virtual reality", "augmented reality", "arcade machine",
            
            # Other Electronics
            "circuit board", "pcb", "microchip", "semiconductor", "led strip", "smart home device",
            "thermostat", "security camera", "doorbell camera", "smart lock", "iot device"
        ]
        
        self.non_ewaste_data = [
            # Organic Waste
            "food waste", "banana peel", "apple core", "orange peel", "vegetable scraps", "fruit scraps",
            "compost", "organic waste", "food scraps", "leftover food", "rotten food",
            
            # Packaging Materials
            "plastic bottle", "water bottle", "soda bottle", "glass bottle", "wine bottle", "beer bottle",
            "cardboard box", "paper box", "shipping box", "cereal box", "pizza box",
            
            # Household Items
            "diaper", "baby diaper", "paper", "newspaper", "magazine", "book", "notebook",
            "clothing", "shirt", "pants", "dress", "shoes", "socks", "hat", "jacket",
            
            # Furniture & Materials
            "furniture", "chair", "table", "desk", "sofa", "couch", "bed", "wardrobe",
            "wood", "wooden board", "plywood", "lumber", "fabric", "textile", "leather",
            
            # Containers & Utensils
            "metal can", "aluminum can", "tin can", "soup can", "ceramic bowl", "ceramic plate",
            "ceramic mug", "ceramic cup", "glass jar", "mason jar", "plastic container",
            
            # Miscellaneous
            "toy", "stuffed animal", "doll", "action figure", "board game", "puzzle",
            "candle", "soap", "shampoo bottle", "toothbrush", "toothpaste tube"
        ]
        
        self.ewaste_labels = ["e-waste"] * len(self.ewaste_data)
        self.non_ewaste_labels = ["not e-waste"] * len(self.non_ewaste_data)
        
        self.data = self.ewaste_data + self.non_ewaste_data
        self.labels = self.ewaste_labels + self.non_ewaste_labels
        
        self._train_model()
    
    def _tokenize(self, text):
        return text.lower().split()
    
    def _train_model(self):
        classes = sorted(set(self.labels))
        class_counts = Counter(self.labels)
        num_docs = len(self.labels)
        class_priors_log = {c: math.log(class_counts[c] / num_docs) for c in classes}
        
        vocab = set()
        word_counts_per_class = {c: Counter() for c in classes}
        total_words_per_class = {c: 0 for c in classes}
        
        for text, cls in zip(self.data, self.labels):
            tokens = self._tokenize(text)
            vocab.update(tokens)
            word_counts_per_class[cls].update(tokens)
            total_words_per_class[cls] += len(tokens)
        
        self.vocab_size = len(vocab)
        self.classes = classes
        self.class_priors_log = class_priors_log
        self.word_counts_per_class = word_counts_per_class
        self.total_words_per_class = total_words_per_class
    
    def predict(self, text):
        tokens = self._tokenize(text)
        scores = {}
        for cls in self.classes:
            log_prob = self.class_priors_log[cls]
            denom = self.total_words_per_class[cls] + self.vocab_size
            for tok in tokens:
                num = self.word_counts_per_class[cls][tok] + 1
                log_prob += math.log(num / denom)
            scores[cls] = log_prob
        return max(scores, key=scores.get)

# E-waste type classifier with comprehensive categories
class EwasteTypeClassifier:
    def __init__(self):
        # Comprehensive training data with specific categories
        self.data = [
            # Computer Components
            "motherboard", "cpu", "processor", "gpu", "graphics card", "ram", "memory", "hard drive", "hdd", "ssd",
            "solid state drive", "power supply", "psu", "cooling fan", "heat sink", "cpu cooler",
            
            # Computers & Laptops
            "laptop", "notebook", "desktop computer", "pc", "macbook", "imac", "chromebook", "netbook",
            "gaming laptop", "workstation", "server", "mini pc", "all-in-one computer",
            
            # Mobile Devices
            "smartphone", "iphone", "android phone", "mobile phone", "cell phone", "tablet", "ipad",
            "android tablet", "kindle", "ereader", "smartwatch", "fitness tracker",
            
            # Audio/Video Equipment
            "speakers", "headphones", "earphones", "bluetooth speaker", "microphone", "webcam",
            "camera", "digital camera", "dslr", "video camera", "camcorder", "drone",
            
            # Office Equipment
            "printer", "scanner", "copier", "fax machine", "projector", "monitor", "display",
            "keyboard", "mouse", "trackpad", "external drive", "usb hub",
            
            # Networking Equipment
            "router", "modem", "switch", "access point", "network equipment", "cable modem",
            "wireless router", "network switch", "ethernet hub",
            
            # Gaming & Entertainment
            "gaming console", "playstation", "xbox", "nintendo", "gameboy", "pda", "handheld console",
            "vr headset", "virtual reality", "augmented reality", "arcade machine",
            
            # Power & Accessories
            "battery", "lithium battery", "lead acid battery", "charger", "power adapter", "cable",
            "usb cable", "hdmi cable", "power cord", "extension cord", "surge protector",
            
            # Other Electronics
            "circuit board", "pcb", "microchip", "semiconductor", "led strip", "smart home device",
            "thermostat", "security camera", "doorbell camera", "smart lock", "iot device",
            "calculator", "electronic dictionary", "portable dvd player", "cd player", "mp3 player",
            "gps device", "pda", "electronic organizer"
        ]
        
        self.labels = [
            # Computer Components
            "computer components", "computer components", "computer components", "computer components", "computer components",
            "computer components", "computer components", "computer components", "computer components", "computer components",
            "computer components", "computer components", "computer components", "computer components", "computer components", "computer components",
            
            # Computers & Laptops
            "computers", "computers", "computers", "computers", "computers", "computers", "computers",
            "computers", "computers", "computers", "computers", "computers", "computers",
            
            # Mobile Devices
            "mobile devices", "mobile devices", "mobile devices", "mobile devices", "mobile devices", "mobile devices", "mobile devices",
            "mobile devices", "mobile devices", "mobile devices", "mobile devices", "mobile devices",
            
            # Audio/Video Equipment
            "audio/video equipment", "audio/video equipment", "audio/video equipment", "audio/video equipment", "audio/video equipment", "audio/video equipment",
            "audio/video equipment", "audio/video equipment", "audio/video equipment", "audio/video equipment", "audio/video equipment", "audio/video equipment",
            
            # Office Equipment
            "office equipment", "office equipment", "office equipment", "office equipment", "office equipment", "office equipment", "office equipment",
            "office equipment", "office equipment", "office equipment", "office equipment", "office equipment",
            
            # Networking Equipment
            "networking equipment", "networking equipment", "networking equipment", "networking equipment", "networking equipment", "networking equipment",
            "networking equipment", "networking equipment", "networking equipment",
            
            # Gaming & Entertainment
            "gaming/entertainment", "gaming/entertainment", "gaming/entertainment", "gaming/entertainment", "gaming/entertainment", "gaming/entertainment", "gaming/entertainment",
            "gaming/entertainment", "gaming/entertainment", "gaming/entertainment", "gaming/entertainment",
            
            # Power & Accessories
            "power/accessories", "power/accessories", "power/accessories", "power/accessories", "power/accessories", "power/accessories",
            "power/accessories", "power/accessories", "power/accessories", "power/accessories", "power/accessories",
            
            # Other Electronics
            "other electronics", "other electronics", "other electronics", "other electronics", "other electronics", "other electronics",
            "other electronics", "other electronics", "other electronics", "other electronics", "other electronics",
            "other electronics", "other electronics", "other electronics", "other electronics", "other electronics",
            "other electronics", "other electronics", "other electronics"
        ]
        
        self._train_model()
    
    def _tokenize(self, text):
        return text.lower().split()
    
    def _train_model(self):
        classes = sorted(set(self.labels))
        class_counts = Counter(self.labels)
        num_docs = len(self.labels)
        class_priors_log = {c: math.log(class_counts[c] / num_docs) for c in classes}
        
        vocab = set()
        word_counts_per_class = {c: Counter() for c in classes}
        total_words_per_class = {c: 0 for c in classes}
        
        for text, cls in zip(self.data, self.labels):
            tokens = self._tokenize(text)
            vocab.update(tokens)
            word_counts_per_class[cls].update(tokens)
            total_words_per_class[cls] += len(tokens)
        
        self.vocab_size = len(vocab)
        self.classes = classes
        self.class_priors_log = class_priors_log
        self.word_counts_per_class = word_counts_per_class
        self.total_words_per_class = total_words_per_class
    
    def predict(self, text):
        tokens = self._tokenize(text)
        scores = {}
        for cls in self.classes:
            log_prob = self.class_priors_log[cls]
            denom = self.total_words_per_class[cls] + self.vocab_size
            for tok in tokens:
                num = self.word_counts_per_class[cls][tok] + 1
                log_prob += math.log(num / denom)
            scores[cls] = log_prob
        return max(scores, key=scores.get)

# Enhanced Recyclable vs Non-recyclable classifier
class RecyclableClassifier:
    def __init__(self):
        # Comprehensive recyclability training data
        self.data = [
            # Highly Recyclable Components
            "motherboard", "cpu", "processor", "ram", "memory", "hard drive", "hdd", "ssd",
            "aluminum case", "steel frame", "copper wire", "plastic keyboard", "glass monitor",
            "circuit board", "pcb", "gold connector", "silver component", "tin solder",
            "aluminum heatsink", "copper heatsink", "steel screws", "aluminum screws",
            "plastic housing", "plastic case", "glass screen", "metal frame",
            
            # Batteries (Special Handling Required)
            "battery", "lithium battery", "lead acid battery", "rechargeable battery",
            "alkaline battery", "button battery", "cell battery", "battery pack",
            "power bank", "ups battery", "car battery", "laptop battery",
            
            # Cables and Wires (Recyclable)
            "usb cable", "hdmi cable", "power cord", "ethernet cable", "audio cable",
            "video cable", "extension cord", "power adapter", "charger", "cable",
            "wire", "electrical wire", "copper cable", "fiber optic cable",
            
            # Displays and Screens (Recyclable)
            "monitor", "display", "screen", "lcd screen", "led screen", "oled screen",
            "crt monitor", "tv screen", "computer monitor", "laptop screen",
            
            # Plastic Components (Recyclable)
            "plastic case", "plastic housing", "plastic cover", "plastic frame",
            "keyboard", "mouse", "plastic buttons", "plastic panel",
            
            # Metal Components (Highly Recyclable)
            "steel case", "aluminum case", "metal frame", "steel frame", "aluminum frame",
            "copper component", "brass component", "steel screws", "aluminum screws",
            "metal brackets", "steel brackets", "aluminum brackets"
        ]
        
        self.labels = [
            # Highly Recyclable Components
            "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable",
            "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable",
            "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable",
            "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable",
            "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable",
            
            # Batteries (Special Handling Required)
            "special handling required", "special handling required", "special handling required", "special handling required",
            "special handling required", "special handling required", "special handling required", "special handling required",
            "special handling required", "special handling required", "special handling required", "special handling required",
            
            # Cables and Wires (Recyclable)
            "recyclable", "recyclable", "recyclable", "recyclable", "recyclable", "recyclable",
            "recyclable", "recyclable", "recyclable", "recyclable", "recyclable", "recyclable", "recyclable", "recyclable",
            
            # Displays and Screens (Recyclable)
            "recyclable", "recyclable", "recyclable", "recyclable", "recyclable", "recyclable",
            "recyclable", "recyclable", "recyclable", "recyclable",
            
            # Plastic Components (Recyclable)
            "recyclable", "recyclable", "recyclable", "recyclable", "recyclable", "recyclable", "recyclable", "recyclable",
            
            # Metal Components (Highly Recyclable)
            "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable",
            "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable",
            "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable", "highly recyclable"
        ]
        
        self._train_model()
    
    def _tokenize(self, text):
        return text.lower().split()
    
    def _train_model(self):
        classes = sorted(set(self.labels))
        class_counts = Counter(self.labels)
        num_docs = len(self.labels)
        class_priors_log = {c: math.log(class_counts[c] / num_docs) for c in classes}
        
        vocab = set()
        word_counts_per_class = {c: Counter() for c in classes}
        total_words_per_class = {c: 0 for c in classes}
        
        for text, cls in zip(self.data, self.labels):
            tokens = self._tokenize(text)
            vocab.update(tokens)
            word_counts_per_class[cls].update(tokens)
            total_words_per_class[cls] += len(tokens)
        
        self.vocab_size = len(vocab)
        self.classes = classes
        self.class_priors_log = class_priors_log
        self.word_counts_per_class = word_counts_per_class
        self.total_words_per_class = total_words_per_class
    
    def predict(self, text):
        tokens = self._tokenize(text)
        scores = {}
        for cls in self.classes:
            log_prob = self.class_priors_log[cls]
            denom = self.total_words_per_class[cls] + self.vocab_size
            for tok in tokens:
                num = self.word_counts_per_class[cls][tok] + 1
                log_prob += math.log(num / denom)
            scores[cls] = log_prob
        return max(scores, key=scores.get)

# Initialize classifiers
ewaste_classifier = EWasteClassifier()
type_classifier = EwasteTypeClassifier()
recycle_classifier = RecyclableClassifier()

# Routes
@app.route('/')
def index():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')

@app.route('/clear')
def clear_session():
    session.clear()
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    print(f"Login route accessed - Method: {request.method}")  # Debug print
    
    if request.method == 'POST':
        username = request.form.get('username', '')
        password = request.form.get('password', '')
        print(f"Login attempt - Username: {username}, Password: {password}")  # Debug print
        
        # Allow any username/password combination for demo purposes
        # In production, implement proper authentication
        if username and password:  # Just check that both are provided
            session['user'] = username
            print(f"Login successful - Redirecting to dashboard")  # Debug print
            return redirect(url_for('dashboard'))
        else:
            print("Login failed - Missing username or password")  # Debug print
            return render_template('login.html', error='Please enter both username and password')
    
    print("Rendering login page")  # Debug print
    return render_template('login.html')

@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

@app.route('/classify', methods=['POST'])
def classify():
    if 'user' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    try:
        # Get data from request
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        image_data = data.get('image', '')
        user_input = data.get('description', '').strip()
        
        # Validate input
        if not user_input and not image_data:
            return jsonify({'error': 'Please provide either an image or description'}), 400
        
        # If image is provided, try to analyze the image
        if image_data:
            try:
                # Decode base64 image
                if ',' in image_data:
                    image_data = image_data.split(',')[1]  # Remove data:image/jpeg;base64, prefix
                
                image_bytes = base64.b64decode(image_data)
                image = Image.open(io.BytesIO(image_bytes))
                
                # Convert to numpy array for OpenCV
                img_array = np.array(image)
                
                # Basic image analysis to determine if it might be e-waste
                # This is a simple heuristic - in production, use proper computer vision models
                if not user_input:
                    # Analyze image characteristics to suggest description
                    height, width = img_array.shape[:2]
                    
                    # Simple heuristics based on image properties
                    if height > width:  # Portrait orientation
                        user_input = "portrait electronic device"
                    else:  # Landscape orientation
                        user_input = "landscape electronic device"
                    
                    # You could add more sophisticated analysis here
                    # For example: color analysis, edge detection, object detection, etc.
                    
            except Exception as img_error:
                return jsonify({'error': f'Image processing error: {str(img_error)}'}), 400
        
        # Ensure we have some input to work with
        if not user_input:
            return jsonify({'error': 'Please describe the item you want to classify'}), 400
        
        # Step 1: Check if it's e-waste
        ewaste_prediction = ewaste_classifier.predict(user_input)
        
        if ewaste_prediction == "not e-waste":
            # Generate specific recommendation based on item type
            recommendation = generate_non_ewaste_recommendation(user_input)
            return jsonify({
                'step': 1,
                'result': 'non electronic',
                'message': 'This item is non-electronic and can be disposed of through regular waste management.',
                'recommendation': recommendation,
                'next_step': None
            })
        
        # Step 2: Classify e-waste type
        type_prediction = type_classifier.predict(user_input)
        
        # Step 3: Check if recyclable
        recycle_prediction = recycle_classifier.predict(user_input)
        
        # Generate detailed recommendations
        recommendations = generate_recommendations(type_prediction, recycle_prediction)
        
        return jsonify({
            'step': 3,
            'result': 'e-waste',
            'type': type_prediction,
            'recyclability': recycle_prediction,
            'message': f'This is {type_prediction} e-waste and is {recycle_prediction}.',
            'recommendations': recommendations,
            'next_step': None
        })
        
    except Exception as e:
        return jsonify({'error': f'Classification error: {str(e)}'}), 500

def generate_non_ewaste_recommendation(item_description):
    """Generate specific disposal recommendations for non-e-waste items"""
    description_lower = item_description.lower()
    
    if any(word in description_lower for word in ["plastic", "bottle", "container"]):
        return "♻️ Rinse and place in recycling bin. Plastic containers are widely recyclable."
    elif any(word in description_lower for word in ["paper", "cardboard", "newspaper", "magazine"]):
        return "♻️ Place in paper recycling bin. Keep dry and clean for best recycling."
    elif any(word in description_lower for word in ["glass", "bottle", "jar"]):
        return "♻️ Remove caps and place in glass recycling bin. Glass is infinitely recyclable."
    elif any(word in description_lower for word in ["metal", "can", "aluminum", "steel"]):
        return "♻️ Rinse and place in metal recycling bin. Metal cans are highly recyclable."
    elif any(word in description_lower for word in ["food", "organic", "banana", "apple", "vegetable", "compost"]):
        return "🌱 Consider composting if organic. Otherwise, dispose in regular trash."
    elif any(word in description_lower for word in ["clothing", "fabric", "textile", "shirt", "pants"]):
        return "👕 Consider donating if in good condition, otherwise dispose in regular trash."
    elif any(word in description_lower for word in ["furniture", "wood", "chair", "table"]):
        return "🪑 Consider donating, selling, or breaking down for disposal. Check local bulk pickup services."
    elif any(word in description_lower for word in ["diaper", "hygiene"]):
        return "🗑️ Dispose in regular trash. These items cannot be recycled."
    else:
        return "🗑️ Dispose in regular trash or check local recycling guidelines for the specific material."

def generate_recommendations(ewaste_type, recyclability):
    """Generate specific recommendations based on e-waste type and recyclability"""
    recommendations = []
    
    if recyclability == "special handling required":
        recommendations.extend([
            "⚠️ Special disposal required - contains hazardous materials",
            "🔋 Remove batteries before disposal if possible",
            "📍 Take to certified e-waste recycling facility",
            "🚫 Do not dispose in regular trash"
        ])
    elif recyclability == "highly recyclable":
        recommendations.extend([
            "✅ Excellent recyclability - valuable materials present",
            "♻️ Take to e-waste recycling center",
            "💰 May have resale value - consider selling",
            "🔧 Check if item can be repaired first"
        ])
    elif recyclability == "recyclable":
        recommendations.extend([
            "♻️ Can be recycled through proper channels",
            "📍 Take to e-waste collection point",
            "🔧 Consider repair or donation if functional",
            "📦 Remove personal data before disposal"
        ])
    
    # Add type-specific recommendations
    if "battery" in ewaste_type.lower():
        recommendations.append("🔋 Batteries require special handling - take to battery collection point")
    elif "computer" in ewaste_type.lower() or "mobile" in ewaste_type.lower():
        recommendations.append("💾 Ensure all personal data is wiped before disposal")
    elif "cable" in ewaste_type.lower() or "wire" in ewaste_type.lower():
        recommendations.append("🔌 Cables can be recycled for copper and plastic content")
    
    return recommendations

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
