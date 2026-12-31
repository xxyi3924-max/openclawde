def send_message(message: str, send_update=None) -> str:
    if send_update:
        result = send_update(message)
        # Managed owner updates return admission status, not a claim of delivery.
        if isinstance(result, str):
            return result
        return "Update sent"
    return "No update channel available"
