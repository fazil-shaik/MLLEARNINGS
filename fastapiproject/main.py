from fastapi import FastAPI,Path,Query,HTTPException
app = FastAPI()
from pydantic import BaseModel

@app.get("/")
def home():
    return {"message":"welcome to home page","status":"success"}

# @app.get("/game")
# def game_name():
#     return {"Game name": "GTA VI","Genre": "Open World","Price": "4999","Available": True}


# games = [
#     {"id": 101, "name": "GTA VI", "genre": "Action"},
#     {"id": 102, "name": "Minecraft", "genre": "Adventure"},
#     {"id": 103, "name": "Call of Duty", "genre": "Action"},
# ]


# @app.get('/games/{game_id}')

# def get_game(game_id:int):
#     for game in games:
#         if game["id"]==game_id:
#             return game

#         return {"message": "Game not found"}


# @app.get("/games")
# def filter_games(genre: str):

#     results = [
#         game for game in games
#         if game["genre"].lower() == genre.lower()
#     ]

#     return {"games": results}


students = [
    {"id": 1, "name": "Alex", "department": "CSE"},
    {"id": 2, "name": "John", "department": "ECE"},
    {"id": 3, "name": "David", "department": "CSE"}
]

@app.get('/student/{student_id}')

def get_student_id(student_id:int):
    for id in students:
        if id["id"]==student_id:
            return id

        return {"message":"student id not found"}


@app.get('/student')

def get_query(department:str):

    result = [
        stu for stu in students
        if stu['department'].lower()==department.lower()
    ]

    return {"Departments":result}

#level 2-pydantic model 

class Student(BaseModel):
    name:str
    age:int
    department:str



@app.post('/students')

def create_student(student:Student):
    return {
        "message": "Student registered successfully",
        "student_data": student,
    }
    


class Game(BaseModel):
    name:str
    price:int
    genre:str
    available:bool


# @app.post("/games")
# def create_game(game:Game):
#     return {
#         "message":"Game added successfully",
#         "game":game
#     }



#response_models

# class GameResponse(BaseModel):
#     id: int
#     name: str
#     price: int
#     genre: str
#     available: bool


# @app.get('/game',response_model=GameResponse)
# def get_game():
#     game = {
#          "id": 101,
#         "name": "GTA VI",
#         "price": 4999,
#         "genre": "Action",
#         "internal_cost": 2000,
#         "available": True
#     }

#     return game



class StudentResponse(BaseModel):
    id: int
    name: str
    age: int
    department: str



@app.get('/studentdata',response_model=StudentResponse)

def get_student_data():

    student = {
    "id": 1,
    "name": "Fazil",
    "age": 24,
    "department": "CSE",
    "internal_marks": 95,
    "password": "secret123"
    
    }

    return student


#understanding query params and path

# @app.get("/games/{game_id}")
# def get_game(
#     game_id: int = Path(gt=0, le=1000),
#     limit: int = Query(default=10, ge=1, le=50)
# ):
#     if game_id<=limit:
#         return{
#             "message":"inside limit go on"
#         }
#     return {
#         "message":"Sorry outside limit no search found"
#     }



@app.get("/product/{product_id}")
def get_product(product_id:int=Path(gt=0,le=5000),limit:int=Query(default=1,ge=1,le=100)):
    return {
        "product_id": product_id,
        "limit": limit
    }




games = [
    {"id": 1, "name": "GTA VI"},
    {"id": 2, "name": "Minecraft"}
]


@app.get("/games/{game_id}")
def get_game(game_id: int):

    for game in games:
        if game["id"] == game_id:
            return game

    raise HTTPException(
        status_code=404,
        detail="Game not found"
    )


products = [
    {"id": 1, "name": "Laptop"},
    {"id": 2, "name": "Mobile"},
    {"id": 3, "name": "Keyboard"}
]


@app.get("/products/{product_id}")

def get_product_details(product_id:int):

    for prod in products:
        if prod["id"]==product_id:
            return prod


    raise HTTPException(
        status_code=404,
        detail="product not found",
    )

# =========done===============