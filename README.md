# Veritas - Deepfake Detection Platform

A professional deepfake detection platform powered by advanced AI models with 98% validation accuracy.

## Features

- 🖼️ **Image Detection**: Analyze images for deepfake manipulation
- 🎥 **Video Detection**: Frame-by-frame video analysis with timeline visualization
- 📊 **Dashboard**: Analytics and detection history
- 🔐 **User Authentication**: Secure JWT-based authentication
- 📈 **Timeline Visualization**: Interactive charts showing detection confidence over time
- 🎯 **High Accuracy**: ResNeXt-50 model with 98% validation accuracy

## Tech Stack

- **Backend**: Flask (Python)
- **Database**: MongoDB Atlas
- **Frontend**: HTML5, CSS3, JavaScript
- **Authentication**: JWT tokens
- **AI Models**: ResNeXt-50 with Attention mechanism

## Installation

### Prerequisites

- Python 3.8+
- MongoDB Atlas account
- API credentials (see Configuration)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/mounisha029/veritas.git
cd veritas
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure environment variables:
```bash
cp .env.example .env
# Edit .env with your credentials
```

4. Run the server:
```bash
python veritas_server.py
```

5. Open your browser:
```
http://localhost:5000
```

## Configuration

Create a `.env` file with the following variables:

```env
MONGODB_URI=your_mongodb_connection_string
DATABASE_NAME=veritas_db
SECRET_KEY=your_secret_key
SIGHT_ENGINE_USER=your_sight_engine_user
SIGHT_ENGINE_SECRET=your_sight_engine_secret
VIDEO_API_URL=your_video_api_url
VIDEO_API_TOKEN=your_video_api_token
```

## Project Structure

```
veritas/
├── veritas_server.py          # Main Flask application
├── video_analyzer.py          # Video detection module
├── config.py                  # Configuration (gitignored)
├── requirements.txt           # Python dependencies
├── templates/                 # HTML templates
│   ├── base.html
│   ├── index.html
│   ├── login.html
│   ├── signup.html
│   ├── dashboard.html
│   ├── image_detection.html
│   └── video_detection.html
├── uploads/                   # Temporary uploads
├── datasets/                  # Training datasets (gitignored)
├── colab_complete/           # Colab training scripts
├── colab_gpu_scripts/        # GPU training scripts
└── colab_scripts/            # Additional training scripts
```

## API Endpoints

### Authentication
- `POST /signup` - Create new account
- `POST /login` - User login
- `GET /logout` - User logout

### Detection
- `POST /api/detect-image` - Analyze image for deepfakes
- `POST /api/detect-video` - Analyze video for deepfakes
- `GET /api/detections` - Get detection history
- `GET /api/status` - Check API status

### Pages
- `GET /` - Landing page
- `GET /dashboard` - User dashboard
- `GET /image-detection` - Image detection page
- `GET /video-detection` - Video detection page

## Model Information

- **Architecture**: ResNeXt-50 with Attention mechanism
- **Validation Accuracy**: 98%
- **Training Dataset**: 140K high-resolution images
- **Parameters**: 26.3M
- **Input Size**: 224x224+

## Training Scripts

Training scripts for Google Colab are included in:
- `colab_complete/` - Complete training pipeline
- `colab_gpu_scripts/` - GPU-optimized scripts
- `colab_scripts/` - Additional training utilities

## Security

- All sensitive credentials are stored in `.env` (gitignored)
- JWT-based authentication with secure tokens
- Password hashing using Werkzeug
- CORS enabled for API access
- Input validation and sanitization

## Development

### Running in Debug Mode

```bash
python veritas_server.py
```

The server will run on `http://localhost:5000` with auto-reload enabled.

### Testing APIs

Both image and video detection APIs are tested on startup.

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is private and proprietary.

## Contact

Mounisha - mounishat029@gmail.com

Project Link: [https://github.com/mounisha029/veritas](https://github.com/mounisha029/veritas)

## Acknowledgments

- ResNeXt-50 architecture
- MongoDB Atlas for database hosting
- Flask framework
- All contributors and testers

---

**Version**: 7.0.0  
**Status**: Production Ready  
**Last Updated**: November 2025
