# **SECC \- Smart Elderly Care Companion**

# **SECC is a full-stack, AI-powered health and safety monitoring system designed to provide peace of mind for the families of elderly individuals.**

This project integrates a deep learning fall detection model with real-time vital sign monitoring, all presented in a professional, modern web application. It serves as a comprehensive solution for proactive elderly care, moving beyond simple manual alerts to an intelligent, automated safety net.

## **chức năng chính (Key Features)**

The application is built on a robust, full-stack architecture, separating the backend intelligence from the frontend user experience.

### **🧠 AI & Backend (Python, Flask, TensorFlow, MongoDB)**

* **High-Accuracy Fall Detection:** At its core is a CNN-LSTM deep learning model trained on the SisFall dataset, achieving **94.47% accuracy** in distinguishing between real falls and normal daily activities.  
* **Real-Time Vitals Monitoring:** The system continuously processes live vital signs (Heart Rate, SpO₂, Body Temperature) and uses a rule-based engine to detect and flag anomalies.  
* **Secure User Authentication:** A complete user management system allows for secure user registration and login, with all credentials hashed and stored safely in MongoDB.  
* **Multi-Tenant Database:** All health data (vitals and alert history) is linked to specific users, ensuring data privacy and allowing the system to scale to multiple users.  
* **Persistent Data Storage:** User profiles and health records are stored in a cloud-hosted MongoDB Atlas database, making the data accessible and persistent.  
* **Efficient Data Logging:** The backend uses high-performance "capped collections" in MongoDB to automatically manage the size of the vitals and history logs, ensuring the database remains fast and efficient.

### **💻 Frontend (React, Next.js, Tailwind CSS)**

* **Professional Multi-Page Website:** A complete website with public-facing pages (Home, Services & Plans, About Us) and a secure, authenticated section for registered users.  
* **Real-Time Dashboard:** After logging in, caregivers are presented with a professional, dark-themed dashboard that displays live data.  
* **Live Status Cards:** Instant visual feedback on fall detection status and any active vitals alerts, with color-coded, animated cards for critical events.  
* **Dynamic Health Charts:** Three separate, real-time charts visualize the historical trends for Heart Rate, SpO₂, and Body Temperature, powered by the Recharts library.  
* **User Profile Management:** A dedicated page where users can view and update their personal and medical information.  
* **Historical Reports:** A "Reports" page that displays a clean, tabular history of all fall and vitals alerts for the logged-in user.

## **🛠️ Tech Stack**

| Component | Technology |
| :---- | :---- |
| **Backend** | Python, Flask, TensorFlow/Keras, MongoDB, PyMongo, python-dotenv |
| **Frontend** | React, Next.js, TypeScript, Tailwind CSS, Recharts, Lucide React |
| **Database** | MongoDB Atlas (Cloud Hosted) |

## **🚀 How to Run the Project**

To run this full-stack application, you will need to start the backend server and the frontend server in two separate terminals.

### **Prerequisites**

* **Git** installed.  
* **Conda** (or another Python environment manager) installed.  
* **Node.js** and **npm** installed.  
* A **MongoDB Atlas** account with a free cluster created.

### **1\. Backend Setup (app.py)**

The backend server is the brain of the application.

\# 1\. Clone the repository  
git clone \[https://github.com/ShivanshJainSJ/SECC.git\](https://github.com/ShivanshJainSJ/SECC.git)  
cd SECC/backend

\# 2\. Create and configure your .env file  
\# Create a new file named '.env' in the 'backend' directory  
\# and paste your MongoDB Atlas connection string into it.  
\# Ensure you replace \<password\> and add the database name 'secc\_db'.  
\# Example: MONGO\_URI="mongodb+srv://user:\<password\>@cluster.mongodb.net/secc\_db?..."

\# 3\. Create a Conda environment and install dependencies  
conda create \--name secc python=3.11  
conda activate secc  
pip install \-r requirements.txt

\# 4\. Run the backend server  
python app.py

Your backend server should now be running on http://127.0.0.1:5000. Leave this terminal open.

### **2\. Frontend Setup (page.tsx)**

The frontend is the user-facing website.

\# 1\. Navigate to the frontend directory in a NEW terminal  
cd ../frontend

\# 2\. Install Node.js dependencies  
npm install

\# 3\. Run the Next.js development server  
npm run dev

Your frontend website will now be running on http://localhost:3000.

### **3\. Accessing the Application**

* **Open your browser** and go to **http://localhost:3000**.  
* You will see the SECC website. You can create an account, log in, and view the dashboard.

### **4\. Testing with the Simulator**

To see live data on your dashboard:

1. **Register a user** on the website with the username **testuser**.  
2. Open a **third terminal window**.  
3. Activate your Conda environment (conda activate secc).  
4. Navigate to the backend directory.  
5. Run the test script:  
   python test\_backend.py

6. Choose a simulation scenario. The data will be sent to your backend, and you will see the updates appear in real-time on your dashboard in the browser.