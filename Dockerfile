# Start from a small Linux image that already has Python
FROM python:3.12-slim

# All following commands run inside this folder in the image
WORKDIR /app

# Install libraries first: Docker reuses this layer until the list changes
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy the project (except what .dockerignore lists)
COPY . .

# Streamlit listens on port 8501
EXPOSE 8501

# The command that runs when a container starts
CMD ["streamlit", "run", "app_ipl.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]