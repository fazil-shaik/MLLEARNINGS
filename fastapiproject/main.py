# # from fastapi import FastAPI

# # app = FastAPI()


# # @app.get("/")
# # def home():
# #     return {"message": "FastAPI is running!"}


# # def get_full_name(first_name, last_name):
# #     full_name = first_name.title() + " " + last_name.title()
# #     return full_name

# # print(get_full_name("john", "doe"))

# # @app.get("/items/{item_id}")
# # def read_item(item_id: int, q: str | None = None):
# #     if(q=="pass"):
# #         return {"item_id": item_id}
# #     return {"item_id":"invalid_item_id"}





# from fastapi import FastAPI,requests,Response,status
# from pydantic import BaseModel
# from fastapi.responses import HTMLResponse
# import httpx,requests
# from starlette.requests import Request
# from starlette.responses import RedirectResponse


# app = FastAPI()

# items = {}


# class Item(BaseModel):
#     name:str
#     age:int
#     occupation:str

# @app.get('/',response_class=HTMLResponse)
# def welcome():
#     return "<h1>Hello, World!</h1>"




# @app.get('/items/{item_id}')
# def read_item(item_id:int):
#     return items.get(item_id,{"error":"not found"})


# @app.post("/items",status_code=status.HTTP_201_CREATED)
# def create_item(item_id:int,item:Item):
#     items[item_id]=item
#     return items[item_id]

# @app.put("/items/{item_id}")
# def update_item(item_id: int, item: Item):
#     if item_id not in items:
#         return {"error": "Not found"}
#     items[item_id] = item
#     return items[item_id]

# @app.delete("/items/{item_id}", status_code=204)
# def delete_item(item_id: int):
#     items.pop(item_id, None)
#     return Response(status_code=204)



# @app.get('/users/{user_id}')
# async def get_user(user_id:int):
#     async with httpx.AsyncClient() as client:
#         response = await client.get(f"https://jsonplaceholder.typicode.com/users/{user_id}")
#         return response.json()

# # @app.get("/data/")
# # async def api_data(request: Request):
# #     params = request.query_params
# #     url = f'https://jsonplaceholder.typicode.com/users/?{params}'
# #     response = RedirectResponse(url=url)
# #     return response


# # items = {}
# # @app.get('/data')
# # async def get_data(request: Request):
# #     async with httpx.AsyncClient() as client:
# #         params = request.query_params
# #         print(params)
# #         response = await client.get("https://jsonplaceholder.typicode.com/users")
# #         result = response.json()

# #         # if(params==result):
# #         #     print("result found")
# #         # else:
# #         #     print("not found")

# #     return [(item["name"], item["email"]) for item in result]   





# dict = {1:"shaik",2:"basha",3:"fazil"}

# print(list(dict.values()))


# list = [1,2,4,4,4,4,5,6]

# result = [x*x for x in list ]

# print(result)

# tupconv = tuple(result)

# print(tupconv)

# setconv = set(tupconv)

# print(setconv)



# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel, EmailStr
# from typing import Optional
# from uuid import uuid4
# from datetime import datetime, timezone

# app = FastAPI(
#     title="FastAPI Load Testing API",
#     description="Backend API for Locust load testing",
#     version="1.0.0",
# )

# # Temporary in-memory storage for demonstration
# users = {}
# leads = {}


# # Schemas

# class LoginRequest(BaseModel):
#     email: EmailStr
#     password: str


# class LeadCreate(BaseModel):
#     name: str
#     email: EmailStr
#     phone: str


# # Health Check

# @app.get("/")
# def home():
#     return {"message": "FastAPI Load Testing API is running"}


# @app.get("/health")
# def health():
#     return {
#         "status": "healthy",
#         "timestamp": datetime.now(timezone.utc).isoformat()
#     }


# # Authentication

# @app.post("/api/auth/login")
# def login(payload: LoginRequest):

#     # Demo authentication only
#     if payload.password != "testpassword":
#         raise HTTPException(
#             status_code=401,
#             detail="Invalid credentials"
#         )

#     # Demo token; replace with real JWT authentication
#     token = str(uuid4())

#     return {
#         "access_token": token,
#         "token_type": "bearer"
#     }


# # Users

# @app.get("/api/users")
# def get_users():

#     return {
#         "total": len(users),
#         "users": list(users.values())
#     }


# # Leads

# @app.post("/api/leads", status_code=201)
# def create_lead(payload: LeadCreate):

#     lead_id = str(uuid4())

#     lead = {
#         "id": lead_id,
#         "name": payload.name,
#         "email": payload.email,
#         "phone": payload.phone,
#         "created_at": datetime.now(timezone.utc).isoformat()
#     }

#     leads[lead_id] = lead

#     return {
#         "message": "Lead created successfully",
#         "lead": lead
#     }


# @app.get("/api/leads")
# def get_leads():

#     return {
#         "total": len(leads),
#         "leads": list(leads.values())
#     }


# @app.get("/api/leads/{lead_id}")
# def get_lead(lead_id: str):

#     lead = leads.get(lead_id)

#     if not lead:
#         raise HTTPException(
#             status_code=404,
#             detail="Lead not found"
#         )

#     return lead


# # Dashboard

# @app.get("/api/dashboard")
# def dashboard():

#     return {
#         "total_users": len(users),
#         "total_leads": len(leads),
#         "status": "operational"
#     }


# # Application Entry Point

# if __name__ == "__main__":
#     import uvicorn

#     uvicorn.run(
#         "app.main:app",
#         host="127.0.0.1",
#         port=8000,
#         reload=True
#     )



