"""Sign in to a data provider. Credentials are stored in your home folder, never in the repository."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=["copernicus", "earthdata"])
    service = parser.parse_args().service

    if service == "copernicus":
        import copernicusmarine

        ok = copernicusmarine.login()
    else:
        import earthaccess

        ok = earthaccess.login(strategy="interactive", persist=True).authenticated

    print("Signed in." if ok else "Sign-in did not succeed.")


if __name__ == "__main__":
    main()
