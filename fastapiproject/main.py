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

