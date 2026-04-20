Install python and add it to PATH

a restart may be required after adding to PATH or reopen the cmd

python --version or py --version

once confirmed

pip install pyside6 easyocr pillow mss numpy
pip install requests
pip install python-dotenv
py -m pip install -U pyinstaller

python screen_ocr_app.py


to build the app
py -m PyInstaller --noconfirm --onefile --windowed screen_ocr_app.py

make sure to have the .exe and .env on the same location
