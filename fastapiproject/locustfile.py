
import os
import random

from locust import HttpUser, task, between


class APIUser(HttpUser):

    wait_time = between(1, 3)

    def on_start(self):

        response = self.client.post(
            "/api/auth/login",
            json={
                "email": os.getenv(
                    "TEST_EMAIL",
                    "test@example.com"
                ),
                "password": os.getenv(
                    "TEST_PASSWORD",
                    "testpassword"
                ),
            },
            name="/api/auth/login",
        )

        if response.status_code == 200:
            token = response.json().get("access_token")

            if token:
                self.client.headers.update({
                    "Authorization": f"Bearer {token}"
                })

    @task(5)
    def get_dashboard(self):
        self.client.get("/api/dashboard")

    @task(4)
    def get_leads(self):
        self.client.get("/api/leads")

    @task(2)
    def get_users(self):
        self.client.get("/api/users")

    @task(1)
    def create_lead(self):
        payload = {
            "name": f"Load Test {random.randint(1000, 999999)}",
            "email": f"load{random.randint(1000, 999999)}@example.com",
            "phone": "9876543210",
        }

        self.client.post(
            "/api/leads",
            json=payload,
            name="/api/leads [POST]"
        )
