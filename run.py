#!/usr/bin/env python3
"""
FruitSense AI - Project Launcher

This is the single entry point for the FruitSense AI project.
It supports launching the backend API server, the frontend Streamlit app,
or both services simultaneously.

Usage:
    python run.py backend      # Start only the FastAPI backend
    python run.py frontend     # Start only the Streamlit frontend
    python run.py both         # Start both services

Author: FruitSense AI Team
Version: 1.0.0
"""

import sys
import os
import subprocess
import signal
import time
import argparse
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime


# ============================================================
# Constants
# ============================================================

BACKEND_HOST = os.getenv("FRUITSENSE_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("FRUITSENSE_PORT", "8000"))
FRONTEND_HOST = os.getenv("STREAMLIT_HOST", "localhost")
FRONTEND_PORT = int(os.getenv("STREAMLIT_PORT", "8501"))

BACKEND_FILE = Path("app/api/server.py")
FRONTEND_FILE = Path("frontend/app.py")
REQUIREMENTS_FILE = Path("requirements.txt")
ENV_FILE = Path(".env")

# Color codes for terminal output
COLORS = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "red": "\033[91m",
    "green": "\033[92m",
    "yellow": "\033[93m",
    "blue": "\033[94m",
    "magenta": "\033[95m",
    "cyan": "\033[96m",
    "white": "\033[97m",
}


# ============================================================
# Logging Setup
# ============================================================

def setup_logging() -> None:
    """Configure logging for the launcher."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


logger = logging.getLogger(__name__)


# ============================================================
# Utility Functions
# ============================================================

def color_text(text: str, color: str) -> str:
    """Wrap text with ANSI color codes."""
    return f"{COLORS.get(color, '')}{text}{COLORS.get('reset', '')}"


def print_banner() -> None:
    """Print the application banner."""
    banner = f"""
{color_text('=' * 50, 'cyan')}
{color_text('🍎 FruitSense AI Launcher', 'green')}
{color_text('=' * 50, 'cyan')}
{color_text(f'📅 {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', 'white')}
"""
    print(banner)


def print_error(message: str) -> None:
    """Print an error message in red."""
    print(color_text(f"❌ ERROR: {message}", "red"))


def print_success(message: str) -> None:
    """Print a success message in green."""
    print(color_text(f"✅ {message}", "green"))


def print_warning(message: str) -> None:
    """Print a warning message in yellow."""
    print(color_text(f"⚠️ {message}", "yellow"))


def print_info(message: str) -> None:
    """Print an info message in blue."""
    print(color_text(f"ℹ️ {message}", "blue"))


def check_file_exists(file_path: Path) -> bool:
    """Check if a file exists."""
    return file_path.exists() and file_path.is_file()


def check_required_files() -> bool:
    """Check if all required files exist."""
    all_exist = True
    
    # Check backend file
    if not check_file_exists(BACKEND_FILE):
        print_error(f"Backend file not found: {BACKEND_FILE}")
        all_exist = False
    
    # Check frontend file
    if not check_file_exists(FRONTEND_FILE):
        print_error(f"Frontend file not found: {FRONTEND_FILE}")
        all_exist = False
    
    return all_exist


def check_environment() -> bool:
    """
    Check if the environment is properly set up.
    
    Returns:
        bool: True if environment is ready, False otherwise.
    """
    try:
        # Check Python version
        if sys.version_info < (3, 9):
            print_warning("Python 3.9+ is recommended for this project")
        
        # Check if requirements are installed (basic check)
        try:
            import fastapi
            import streamlit
            import uvicorn
        except ImportError as e:
            print_error(f"Missing required package: {e}")
            print_info(f"Run: pip install -r {REQUIREMENTS_FILE}")
            return False
        
        return True
        
    except Exception as e:
        print_error(f"Environment check failed: {e}")
        return False


def get_available_port(port: int, max_attempts: int = 10) -> Optional[int]:
    """
    Check if a port is available and find an alternative if not.
    
    Args:
        port: The port to check.
        max_attempts: Maximum number of attempts to find an available port.
        
    Returns:
        Optional[int]: An available port, or None if none found.
    """
    import socket
    
    for i in range(max_attempts):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", port + i))
            sock.close()
            return port + i
        except OSError:
            continue
    
    return None


# ============================================================
# Service Launcher Classes
# ============================================================

class ServiceLauncher:
    """
    Base class for service launchers.
    
    This class handles the common logic for launching and managing
    subprocesses for services.
    """
    
    def __init__(self, name: str, command: List[str], env: Optional[Dict[str, str]] = None):
        """
        Initialize the service launcher.
        
        Args:
            name: Name of the service.
            command: Command to run as a list of strings.
            env: Optional environment variables to pass.
        """
        self.name = name
        self.command = command
        self.env = env or os.environ.copy()
        self.process: Optional[subprocess.Popen] = None
        self.running = False
    
    def start(self) -> bool:
        """
        Start the service.
        
        Returns:
            bool: True if started successfully, False otherwise.
        """
        try:
            self.process = subprocess.Popen(
                self.command,
                env=self.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self.running = True
            return True
        except Exception as e:
            print_error(f"Failed to start {self.name}: {e}")
            return False
    
    def stop(self) -> None:
        """Stop the service gracefully."""
        if self.process and self.running:
            try:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2)
                self.running = False
                print_info(f"{self.name} stopped")
            except Exception as e:
                print_warning(f"Error stopping {self.name}: {e}")
    
    def is_running(self) -> bool:
        """Check if the service is running."""
        if self.process and self.running:
            return self.process.poll() is None
        return False


class BackendLauncher(ServiceLauncher):
    """
    Launcher for the FastAPI backend service.
    """
    
    def __init__(self, host: str = BACKEND_HOST, port: int = BACKEND_PORT):
        """
        Initialize the backend launcher.
        
        Args:
            host: Host to bind to.
            port: Port to bind to.
        """
        self.host = host
        self.port = port
        
        # Check for available port
        available_port = get_available_port(port)
        if available_port is None:
            raise RuntimeError(f"No available port found starting from {port}")
        
        self.port = available_port
        
        command = [
            sys.executable,
            "-m",
            "uvicorn",
            "app.api.server:app",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--reload",
            "--log-level",
            "info",
        ]
        
        super().__init__("Backend API", command)
    
    def start(self) -> bool:
        """Start the backend service."""
        print_info(f"Starting Backend on http://{self.host}:{self.port}")
        return super().start()


class FrontendLauncher(ServiceLauncher):
    """
    Launcher for the Streamlit frontend service.
    """
    
    def __init__(self, host: str = FRONTEND_HOST, port: int = FRONTEND_PORT):
        """
        Initialize the frontend launcher.
        
        Args:
            host: Host to bind to.
            port: Port to bind to.
        """
        self.host = host
        self.port = port
        
        # Check for available port
        available_port = get_available_port(port)
        if available_port is None:
            raise RuntimeError(f"No available port found starting from {port}")
        
        self.port = available_port
        
        command = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(FRONTEND_FILE),
            "--server.address",
            self.host,
            "--server.port",
            str(self.port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ]
        
        super().__init__("Frontend", command)
    
    def start(self) -> bool:
        """Start the frontend service."""
        print_info(f"Starting Frontend on http://{self.host}:{self.port}")
        return super().start()


# ============================================================
# Main Application
# ============================================================

class FruitSenseLauncher:
    """
    Main launcher application for FruitSense AI.
    
    This class orchestrates the launching of backend and frontend services.
    """
    
    def __init__(self):
        """Initialize the launcher."""
        self.backend: Optional[BackendLauncher] = None
        self.frontend: Optional[FrontendLauncher] = None
        self.shutdown_requested = False
        
        # Set up signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum: int, frame) -> None:
        """
        Handle termination signals.
        
        Args:
            signum: Signal number.
            frame: Current stack frame.
        """
        print("\n")
        print_info("Received shutdown signal. Stopping services...")
        self.shutdown_requested = True
        self.stop_all()
        sys.exit(0)
    
    def launch_backend(self) -> bool:
        """
        Launch the backend service.
        
        Returns:
            bool: True if launched successfully, False otherwise.
        """
        try:
            self.backend = BackendLauncher()
            if self.backend.start():
                print_success("✅ Backend started")
                return True
            else:
                print_error("Failed to start backend")
                return False
        except Exception as e:
            print_error(f"Error launching backend: {e}")
            return False
    
    def launch_frontend(self) -> bool:
        """
        Launch the frontend service.
        
        Returns:
            bool: True if launched successfully, False otherwise.
        """
        try:
            self.frontend = FrontendLauncher()
            if self.frontend.start():
                print_success("✅ Frontend started")
                return True
            else:
                print_error("Failed to start frontend")
                return False
        except Exception as e:
            print_error(f"Error launching frontend: {e}")
            return False
    
    def launch_both(self) -> None:
        """Launch both backend and frontend services."""
        # Launch backend
        backend_success = self.launch_backend()
        
        # Give backend a moment to start
        time.sleep(1)
        
        # Launch frontend
        frontend_success = self.launch_frontend()
        
        # Check if both started
        if backend_success and frontend_success:
            print("")
            print_success("✅ Both services running successfully")
            print("")
            print(f"🌐 Backend:  {color_text(f'http://{BACKEND_HOST}:{self.backend.port}', 'cyan')}")
            print(f"🌐 Frontend: {color_text(f'http://{FRONTEND_HOST}:{self.frontend.port}', 'cyan')}")
            print("")
            print(f"📚 API Docs: {color_text(f'http://{BACKEND_HOST}:{self.backend.port}/docs', 'cyan')}")
            print("")
            print_info("Press Ctrl+C to stop all services")
            
            # Keep the main thread alive
            while not self.shutdown_requested:
                # Check if services are still running
                if self.backend and not self.backend.is_running():
                    print_warning("Backend service stopped unexpectedly")
                if self.frontend and not self.frontend.is_running():
                    print_warning("Frontend service stopped unexpectedly")
                
                # If either service died, exit
                if (self.backend and not self.backend.is_running()) or \
                   (self.frontend and not self.frontend.is_running()):
                    print_warning("One or more services stopped. Shutting down...")
                    self.stop_all()
                    break
                
                time.sleep(1)
        else:
            print_error("Failed to start all services")
            self.stop_all()
    
    def launch_backend_only(self) -> None:
        """Launch only the backend service."""
        if self.launch_backend():
            print("")
            print_success("✅ Backend running")
            print("")
            print(f"🌐 Backend:  {color_text(f'http://{BACKEND_HOST}:{self.backend.port}', 'cyan')}")
            print(f"📚 API Docs: {color_text(f'http://{BACKEND_HOST}:{self.backend.port}/docs', 'cyan')}")
            print("")
            print_info("Press Ctrl+C to stop the service")
            
            # Keep the main thread alive
            while not self.shutdown_requested:
                if self.backend and not self.backend.is_running():
                    print_warning("Backend service stopped unexpectedly")
                    break
                time.sleep(1)
    
    def launch_frontend_only(self) -> None:
        """Launch only the frontend service."""
        if self.launch_frontend():
            print("")
            print_success("✅ Frontend running")
            print("")
            print(f"🌐 Frontend: {color_text(f'http://{FRONTEND_HOST}:{self.frontend.port}', 'cyan')}")
            print("")
            print_info("Press Ctrl+C to stop the service")
            
            # Keep the main thread alive
            while not self.shutdown_requested:
                if self.frontend and not self.frontend.is_running():
                    print_warning("Frontend service stopped unexpectedly")
                    break
                time.sleep(1)
    
    def stop_all(self) -> None:
        """Stop all running services."""
        if self.backend:
            self.backend.stop()
        if self.frontend:
            self.frontend.stop()
        
        print_success("All services stopped")
    
    def run(self, mode: str) -> None:
        """
        Run the launcher in the specified mode.
        
        Args:
            mode: One of 'backend', 'frontend', or 'both'.
        """
        # Print banner
        print_banner()
        
        # Check for required files
        if not check_required_files():
            print_error("Required files are missing. Please check the project structure.")
            sys.exit(1)
        
        # Check environment
        if not check_environment():
            print_error("Environment check failed. Please fix the issues and try again.")
            sys.exit(1)
        
        # Launch based on mode
        try:
            if mode == "backend":
                self.launch_backend_only()
            elif mode == "frontend":
                self.launch_frontend_only()
            elif mode == "both":
                self.launch_both()
            else:
                print_error(f"Unknown mode: {mode}")
                print_info("Valid modes: backend, frontend, both")
                sys.exit(1)
        except KeyboardInterrupt:
            print("\n")
            print_info("Shutdown requested by user")
            self.stop_all()
        except Exception as e:
            print_error(f"Unexpected error: {e}")
            self.stop_all()
            sys.exit(1)


# ============================================================
# Entry Point
# ============================================================

def main() -> None:
    """
    Main entry point for the FruitSense AI launcher.
    
    Parses command-line arguments and launches the appropriate services.
    """
    # Set up logging
    setup_logging()
    
    # Parse arguments
    parser = argparse.ArgumentParser(
        description="FruitSense AI - Launch the backend and/or frontend services.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py backend      # Start only the FastAPI backend
  python run.py frontend     # Start only the Streamlit frontend
  python run.py both         # Start both services
        """
    )
    
    parser.add_argument(
        "mode",
        choices=["backend", "frontend", "both"],
        help="Service to launch: backend (API server), frontend (Streamlit UI), or both."
    )
    
    parser.add_argument(
        "--host",
        default=BACKEND_HOST,
        help=f"Host for the backend server (default: {BACKEND_HOST})"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=BACKEND_PORT,
        help=f"Port for the backend server (default: {BACKEND_PORT})"
    )
    
    args = parser.parse_args()
    
    # Update environment variables from args
    if args.host:
        os.environ["FRUITSENSE_HOST"] = args.host
    if args.port:
        os.environ["FRUITSENSE_PORT"] = str(args.port)
    
    # Run the launcher
    launcher = FruitSenseLauncher()
    launcher.run(args.mode)


if __name__ == "__main__":
    main()



