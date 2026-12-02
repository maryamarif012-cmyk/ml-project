# Diabetes Readmission Prediction

A machine learning application that predicts the likelihood of early hospital readmission for diabetic patients. The project integrates a trained machine learning model with a Flask backend and an Angular frontend, supported by a GitHub Actions CI/CD pipeline and GitHub Pages deployment.

**Dataset:** Diabetes 130-US Hospitals for Years 1999–2008

---

## 1. Dataset Characteristics

- Approximately 101,766 hospital encounters.
- 50 original data columns.
- **Target variable:** `readmitted`
- **Original readmission categories:** `<30`, `>30`, and `NO`.

## 2. Technologies Used

### Frontend
- Angular
- TypeScript
- HTML
- CSS
- Nginx

### Backend
- Python
- Flask
- REST API

### Machine Learning and Data Processing
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Joblib

### CI/CD and Deployment
- Git
- GitHub
- GitHub Actions
- GitHub Pages
- Docker
- Docker Compose

---

## 3. Docker Containerization

The application is containerized using Docker and Docker Compose.

Two separate containers are used:

| Container | Description | Port |
|---|---|---|
| `diabetes-backend` | Flask backend and trained ML model | 5000 |
| `diabetes-frontend` | Angular frontend served through Nginx | 8080 |

### Docker Files

- `backend/Dockerfile` – Builds the Flask backend image.
- `frontend/Dockerfile` – Builds the Angular frontend and serves it through Nginx.
- `frontend/nginx.conf` – Configures frontend routing and backend API proxying.
- `docker-compose.yml` – Defines and runs both application services.

## 4. Running the Application Using Docker

### Step 1: Open the project directory

```powershell
cd "D:\Dev Ops\ml-project"
```

### Step 2: Build Docker images

```powershell
docker compose build
```

### Step 3: Start the containers

```powershell
docker compose up -d
```

### Step 4: Check running containers

```powershell
docker ps
```

### Step 5: Access the application

Frontend:

```text
http://localhost:8080
```

Backend health API:

```text
http://localhost:5000/api/health
```

### Step 6: View backend logs

```powershell
docker logs diabetes-backend
```

### Step 7: View frontend logs

```powershell
docker logs diabetes-frontend
```

### Step 8: Stop the containers

```powershell
docker compose down
```

## 5. Docker Verification

The following commands can be used to verify the Docker deployment:

```powershell
docker ps
docker compose config
docker compose logs
docker compose ps
```

Successful deployment should show both containers running:

- `diabetes-backend`
- `diabetes-frontend`

The frontend is accessible through port `8080`, while the backend API is accessible through port `5000`.

## 6. Backend Health Check

Use the following PowerShell command to verify that the backend and trained model are working:

```powershell
Invoke-RestMethod http://localhost:5000/api/health
```

The response should indicate that the model is loaded successfully.

---

## 7. Conclusion

The Diabetes Readmission Prediction application integrates machine learning with a Flask REST API and an Angular frontend. Docker and Docker Compose provide separate containers for the frontend and backend, making the application easier to build, run, test, and manage consistently.