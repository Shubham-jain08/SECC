import os
from pymongo import MongoClient
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

print("Attempting to connect to MongoDB...")
print("-----------------------------------------")

# Get the connection string from your .env file
MONGO_URI = os.getenv("MONGO_URI")

if not MONGO_URI:
    print("!!!!!! FATAL ERROR: MONGO_URI not found in your .env file.")
    print("!!!!!! Please ensure the .env file exists and the variable is set.")
else:
    try:
        # Create a new client and connect to the server
        # The serverSelectionTimeoutMS=5000 will make it fail faster if it can't connect
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        
        # The 'ping' command is sent to confirm a successful connection.
        client.admin.command('ping')
        
        print("\n ✅ ✅ ✅ MongoDB Connection Successful! ✅ ✅ ✅")
        print("Your connection string and network access are configured correctly.")
        print("The problem is likely within the Flask application's configuration.")

    except Exception as e:
        print("\n❌ ❌ ❌ MongoDB Connection FAILED. ❌ ❌ ❌")
        print("\nThis means the issue is with your connection string, network access, or a firewall.")
        print("------------------- ERROR DETAILS -------------------")
        print(e)
        print("---------------------------------------------------")
        print("\nCommon reasons for this failure:")
        print("1. Incorrect Password: Double-check the password in your .env file.")
        print("2. Network Access: Ensure '0.0.0.0/0' (Allow Access from Anywhere) is ACTIVE in MongoDB Atlas.")
        print("3. Firewall: Your computer's firewall or antivirus might be blocking the connection.")


    
