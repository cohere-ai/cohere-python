import typing

from .aws_client import AwsClient, AwsClientV2
from .manually_maintained.cohere_aws.client import Client


class SagemakerClient(AwsClient):
    sagemaker_finetuning: Client

    def __init__(
            self,
            *,
            aws_access_key: typing.Optional[str] = None,
            aws_secret_key: typing.Optional[str] = None,
            aws_session_token: typing.Optional[str] = None,
            aws_region: typing.Optional[str] = None,
            timeout: typing.Optional[float] = None,
            max_retries: typing.Optional[int] = None,
    ):
        AwsClient.__init__(
            self,
            service="sagemaker",
            aws_access_key=aws_access_key,
            aws_secret_key=aws_secret_key,
            aws_session_token=aws_session_token,
            aws_region=aws_region,
            timeout=timeout,
            max_retries=max_retries,
        )
        try:
            self.sagemaker_finetuning = Client(aws_region=aws_region)
        except Exception:
            pass


class SagemakerClientV2(AwsClientV2):
    sagemaker_finetuning: Client

    def __init__(
            self,
            *,
            aws_access_key: typing.Optional[str] = None,
            aws_secret_key: typing.Optional[str] = None,
            aws_session_token: typing.Optional[str] = None,
            aws_region: typing.Optional[str] = None,
            timeout: typing.Optional[float] = None,
            max_retries: typing.Optional[int] = None,
    ):
        AwsClientV2.__init__(
            self,
            service="sagemaker",
            aws_access_key=aws_access_key,
            aws_secret_key=aws_secret_key,
            aws_session_token=aws_session_token,
            aws_region=aws_region,
            timeout=timeout,
            max_retries=max_retries,
        )
        try:
            self.sagemaker_finetuning = Client(aws_region=aws_region)
        except Exception:
            pass