# Bank Marketing data

The project uses the 45,211-row `bank-full.csv` from the [UCI Bank Marketing archive](https://archive.ics.uci.edu/static/public/222/bank+marketing.zip). S. Moro, P. Rita and P. Cortez published the [dataset](https://doi.org/10.24432/C5K306) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The notebook and Python script cache the semicolon-separated file in this directory. To work offline, open the downloaded archive, then open `bank.zip` inside it. Copy `bank-full.csv` here without sorting, shuffling or changing the separator. The smaller sample and the additional data use different rows or columns.

The known source file has SHA-256 digest `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`. From the project root you can check it with `sha256sum data/bank-full.csv` on Ubuntu.

The original CSV stays out of Git. The analysis removes call duration, encodes the subscription label and derives flags for previous contact, negative balance and loans.
