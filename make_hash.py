"""Create a salted password hash for Streamlit secrets.
Usage:  python make_hash.py            (asks for the password)
"""
import getpass, hashlib, secrets, sys

ITER = 200_000

def make(password: str):
    salt = secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ITER).hex()
    return salt, h

if __name__ == "__main__":
    pw = getpass.getpass("Password: ")
    salt, h = make(pw)
    print(f'salt = "{salt}"\nhash = "{h}"')
