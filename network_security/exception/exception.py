import sys
from types import ModuleType


class NetworkSecurityException(Exception):
    def __init__(self, error_message: Exception | str, error_detail: ModuleType = sys):
        super().__init__(str(error_message))
        self.error_message = str(error_message)

        _, _, exc_tb = error_detail.exc_info()
        if exc_tb is not None:
            self.line_number = exc_tb.tb_lineno
            self.file_name = exc_tb.tb_frame.f_code.co_filename
        else:
            self.line_number = -1
            self.file_name = "unknown"

    def __str__(self) -> str:
        return (
            f"Error occurred in script: [{self.file_name}] "
            f"at line number: [{self.line_number}] "
            f"error message: [{self.error_message}]"
        )
