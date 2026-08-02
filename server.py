from http.server import HTTPServer, SimpleHTTPRequestHandler
import os
import logging
import json
from datetime import datetime
import sys

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('server_debug.log')
    ]
)
logger = logging.getLogger('LMSDebugServer')

class CORSRequestHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        """Override to use our logger instead of stderr"""
        logger.info("%s - %s", self.address_string(), format % args)

    def log_error(self, format, *args):
        """Override to use our logger for errors"""
        logger.error("%s - %s", self.address_string(), format % args)

    def log_debug(self, message, data=None):
        """Custom debug logging with optional data"""
        if data:
            logger.debug(f"{message} - Data: {json.dumps(data, indent=2)}")
        else:
            logger.debug(message)

    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

    def do_OPTIONS(self):
        self.log_debug("Handling OPTIONS request")
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        """Handle GET requests with detailed logging"""
        self.log_debug("Received GET request", {
            "path": self.path,
            "headers": dict(self.headers),
            "client_address": self.client_address,
            "command": self.command
        })

        try:
            # Log the current working directory
            cwd = os.getcwd()
            self.log_debug(f"Current working directory: {cwd}")

            # Get the translated path
            translated_path = self.translate_path(self.path)
            self.log_debug(f"Translated path: {translated_path}")

            # Check if file exists
            if os.path.isfile(translated_path):
                self.log_debug(f"File exists: {translated_path}")
                file_size = os.path.getsize(translated_path)
                self.log_debug(f"File size: {file_size} bytes")
            else:
                self.log_debug(f"File not found: {translated_path}")
                self.log_debug("Directory contents:", {
                    "directory": os.path.dirname(translated_path),
                    "files": os.listdir(os.path.dirname(translated_path)) if os.path.exists(os.path.dirname(translated_path)) else "Directory not found"
                })

            # Proceed with the request
            super().do_GET()

        except Exception as e:
            self.log_error(f"Error handling GET request: {str(e)}")
            self.send_error(500, f"Internal server error: {str(e)}")

    def translate_path(self, path):
        """Translate URL path to filesystem path with detailed logging"""
        self.log_debug("Translating path", {
            "original_path": path,
            "current_directory": os.getcwd()
        })

        # Remove query parameters
        path = path.split('?', 1)[0]
        path = path.split('#', 1)[0]
        
        # Normalize path
        path = os.path.normpath(path)
        self.log_debug(f"Normalized path: {path}")
        
        # Special handling for lms-core-ai paths
        if path.startswith('/lms-core-ai/'):
            # Get the absolute path to the project root
            root_dir = os.path.dirname(os.path.abspath(__file__))
            # Construct the full path
            full_path = os.path.join(root_dir, path.lstrip('/'))
            self.log_debug("Handling lms-core-ai path", {
                "root_dir": root_dir,
                "constructed_path": full_path,
                "path_exists": os.path.exists(full_path),
                "is_file": os.path.isfile(full_path) if os.path.exists(full_path) else False
            })
            return full_path
        
        # Default handling for other paths
        default_path = super().translate_path(path)
        self.log_debug("Using default path translation", {
            "translated_path": default_path,
            "path_exists": os.path.exists(default_path),
            "is_file": os.path.isfile(default_path) if os.path.exists(default_path) else False
        })
        return default_path

def run_server(port=8000):
    """Run the server with startup logging"""
    try:
        # Change to the project root directory
        root_dir = os.path.dirname(os.path.abspath(__file__))
        os.chdir(root_dir)
        
        logger.info("Starting server with configuration:")
        logger.info(f"Root directory: {root_dir}")
        logger.info(f"Port: {port}")
        
        # Log important file paths
        important_paths = {
            "ml_model_responses": os.path.join(root_dir, "lms-core-ai", "dataset", "ml_model_responses.json"),
            "learning_paths": os.path.join(root_dir, "lms-core-ai", "dataset", "learning_paths.json"),
            "html_file": os.path.join(root_dir, "frontend", "learning_management_debug.html")
        }
        
        logger.info("Checking important file paths:")
        for name, path in important_paths.items():
            exists = os.path.exists(path)
            size = os.path.getsize(path) if exists else "N/A"
            logger.info(f"  {name}: {'✓' if exists else '✗'} ({path})")
            if exists:
                logger.info(f"    Size: {size} bytes")
                logger.info(f"    Last modified: {datetime.fromtimestamp(os.path.getmtime(path))}")
        
        server_address = ('', port)
        httpd = HTTPServer(server_address, CORSRequestHandler)
        
        logger.info(f"\nServer running at http://localhost:{port}")
        logger.info("Available paths:")
        logger.info(f"  - http://localhost:{port}/lms-core-ai/dataset/ml_model_responses.json")
        logger.info(f"  - http://localhost:{port}/lms-core-ai/dataset/learning_paths.json")
        logger.info(f"  - http://localhost:{port}/frontend/learning_management_debug.html")
        logger.info("\nPress Ctrl+C to stop the server")
        
        httpd.serve_forever()
    except Exception as e:
        logger.error(f"Server error: {str(e)}")
        raise

if __name__ == '__main__':
    run_server() 