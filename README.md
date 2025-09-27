# E-Waste Classification System

A comprehensive web application that uses computer vision and machine learning to classify electronic waste items through a multi-step process.

## Features

### 🔐 Authentication System
- Secure login page with demo credentials
- Session management
- User-friendly interface

### 📸 Camera Integration
- Real-time camera capture
- Photo capture functionality
- Alternative text description input

### 🤖 Multi-Step Classification Process

#### Step 1: E-Waste Detection
- Determines if an item is electronic waste or not
- Uses machine learning classification
- If not e-waste: Shows "Not E-Waste" result

#### Step 2: E-Waste Type Classification (if e-waste detected)
- Classifies the type of e-waste:
  - Computer components
  - Computer
  - Mobile device
  - Electronics
  - Audio device
  - Office equipment
  - Networking
  - Battery
  - Accessory

#### Step 3: Recyclability Assessment (if e-waste detected)
- Determines recyclability:
  - **Recyclable**: Can be processed for recycling
  - **Special Handling**: Requires special disposal procedures

### 🎨 Modern UI/UX
- Responsive design
- Step-by-step visual indicators
- Beautiful gradient backgrounds
- Real-time feedback
- Loading animations

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- Webcam (optional, can use text descriptions)

### Installation Steps

1. **Clone or download the project**
   ```bash
   cd "E waste"
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate virtual environment**
   - Windows (PowerShell):
     ```bash
     .\.venv\Scripts\Activate.ps1
     ```
   - Windows (Command Prompt):
     ```bash
     .\.venv\Scripts\activate.bat
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Access the application**
   - Open your browser
   - Go to: `http://localhost:5000`

## Usage Guide

### Login
- **Any Username/Password**: Enter any username and password you prefer
- **Example**: `john` / `mypassword123` or `surya` / `secret123`

### Classification Process

#### Method 1: Camera Capture
1. Click "Start Camera" to access your webcam
2. Position the item in front of the camera
3. Click "Capture Photo" to take a picture
4. The system will automatically classify the item

#### Method 2: Text Description
1. Enter a description in the text field (e.g., "old smartphone", "broken laptop")
2. Click "Classify Description"
3. The system will analyze and classify the item

### Understanding Results

#### Not E-Waste Result
- Shows: "This item is not electronic waste"
- Process stops here

#### E-Waste Result
Shows comprehensive information:
- **E-Waste Detection**: Confirms it's electronic waste
- **Type**: Specific category (computer, mobile device, etc.)
- **Recyclability**: Whether it can be recycled or needs special handling

## Technical Details

### Machine Learning Models
The application uses three specialized classifiers:

1. **E-Waste Classifier**: Distinguishes electronic waste from other items
2. **Type Classifier**: Categorizes different types of e-waste
3. **Recyclability Classifier**: Determines recycling potential

### Technologies Used
- **Backend**: Flask (Python web framework)
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5
- **Computer Vision**: OpenCV, PIL
- **Machine Learning**: Custom Naive Bayes implementation
- **Camera**: WebRTC getUserMedia API

### File Structure
```
E waste/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── templates/
│   ├── login.html        # Login page template
│   └── dashboard.html    # Main dashboard template
├── recycle predict.py    # Original classification script
└── README.md            # This file
```

## API Endpoints

### POST /classify
Classifies an item based on image or description.

**Request Body:**
```json
{
    "image": "base64_encoded_image_data",
    "description": "item description"
}
```

**Response:**
```json
{
    "step": 3,
    "result": "e-waste",
    "type": "mobile device",
    "recyclability": "recyclable",
    "message": "This is mobile device e-waste and is recyclable."
}
```

## Customization

### Adding New E-Waste Types
Edit the training data in `app.py`:

```python
# In EwasteTypeClassifier class
self.data = [
    "your_new_item", "another_item"
]
self.labels = [
    "new_category", "another_category"
]
```

### Modifying Classification Logic
The classification models use Naive Bayes with Laplace smoothing. You can:
- Add more training data
- Modify feature extraction
- Adjust classification thresholds

## Troubleshooting

### Camera Not Working
- Ensure browser has camera permissions
- Try using text description instead
- Check if camera is being used by another application

### Classification Issues
- Try more specific descriptions
- Ensure the item is clearly visible in the camera
- Check if the item type is covered in training data

### Installation Problems
- Ensure Python 3.8+ is installed
- Check virtual environment activation
- Verify all dependencies are installed

## Future Enhancements

- [ ] Image recognition using deep learning models
- [ ] Database integration for storing classification history
- [ ] Mobile app version
- [ ] Multi-language support
- [ ] Advanced recycling recommendations
- [ ] Integration with local recycling centers

## Contributing

Feel free to contribute by:
- Adding new e-waste categories
- Improving the UI/UX
- Enhancing the machine learning models
- Adding new features

## License

This project is open source and available under the MIT License.

---

**Note**: This application is designed for educational and demonstration purposes. For production use in waste management, additional validation and testing would be required.