FROM python:3.13.3

WORKDIR /main

COPY . .

CMD ["python", "main.py"]