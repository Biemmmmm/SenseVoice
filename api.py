import uvicorn

from sensevoice_service import Settings, create_app

settings = Settings.from_env()
app = create_app(settings=settings)


if __name__ == "__main__":
    uvicorn.run(app, host=settings.host, port=settings.port)
