# Retries

The default retry limit is three attempts per request.
Beacon uses exponential backoff with a base delay of 200 milliseconds.
Disable retries by setting `max_attempts=1`.
A 429 response respects the server's `Retry-After` header.
