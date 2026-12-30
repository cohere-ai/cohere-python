"""Regression tests for cohere_aws exception handling, finetune, and SagemakerClient (#865)."""

from unittest.mock import MagicMock, patch

import botocore.exceptions  # type: ignore[import-untyped, import-not-found]
import pytest

from cohere.manually_maintained.cohere_aws.client import Client as CohereAwsClient
from cohere.manually_maintained.cohere_aws.error import CohereError
from cohere.manually_maintained.cohere_aws.mode import Mode
from cohere.sagemaker_client import SagemakerClient, SagemakerClientV2


def test_does_endpoint_exist_catches_botocore_client_error() -> None:
    client = object.__new__(CohereAwsClient)
    client._service_client = MagicMock()
    client._service_client.describe_endpoint.side_effect = botocore.exceptions.ClientError(
        {"Error": {"Code": "ValidationException", "Message": "Not found"}},
        "DescribeEndpoint",
    )

    assert client._does_endpoint_exist("missing-endpoint") is False


def test_summarize_catches_endpoint_connection_error() -> None:
    client = object.__new__(CohereAwsClient)
    client.mode = Mode.SAGEMAKER
    client._endpoint_name = "my-ep"  # type: ignore[assignment]
    client._client = MagicMock()
    client._client.invoke_endpoint.side_effect = botocore.exceptions.EndpointConnectionError(
        endpoint_url="https://example.invalid"
    )

    with pytest.raises(CohereError):
        client.summarize(text="hello world")


def test_bedrock_create_finetune_without_eval_data_no_unbound_local() -> None:
    client = object.__new__(CohereAwsClient)
    client.mode = Mode.BEDROCK
    client._service_client = MagicMock()
    client._service_client.create_model_customization_job.return_value = {"jobArn": "arn:aws:bedrock:us-east-1:123:job/1"}

    arn = client._bedrock_create_finetune(
        name="my-model",
        train_data="s3://bucket/train.jsonl",
        s3_models_dir="s3://bucket/out/",
        base_model="cohere.command-light-text-v14",
        eval_data=None,
        role="arn:aws:iam::123:role/BedrockRole",
    )

    assert arn == "arn:aws:bedrock:us-east-1:123:job/1"
    call_kwargs = client._service_client.create_model_customization_job.call_args.kwargs
    assert "validationDataConfig" not in call_kwargs
    assert call_kwargs["hyperParameters"] == {}


def test_bedrock_create_finetune_does_not_mutate_caller_params() -> None:
    client = object.__new__(CohereAwsClient)
    client.mode = Mode.BEDROCK
    client._service_client = MagicMock()
    client._service_client.create_model_customization_job.return_value = {"jobArn": "arn:job"}
    caller_params = {"epochCount": "2"}

    client._bedrock_create_finetune(
        name="my-model",
        train_data="s3://bucket/train.jsonl",
        s3_models_dir="s3://bucket/out/",
        base_model="cohere.command-light-text-v14",
        training_parameters=caller_params,
        role="arn:aws:iam::123:role/BedrockRole",
    )

    assert caller_params == {"epochCount": "2"}


def test_sagemaker_client_sets_finetuning_none_on_init_failure_and_forwards_creds() -> None:
    with patch("cohere.sagemaker_client.AwsClient.__init__", return_value=None), patch(
        "cohere.sagemaker_client.Client", side_effect=ImportError("sagemaker missing")
    ) as mock_cls:
        client = SagemakerClient(
            aws_access_key="ak",
            aws_secret_key="sk",
            aws_session_token="st",
            aws_region="us-east-1",
        )
        assert client.sagemaker_finetuning is None
        mock_cls.assert_called_once_with(
            aws_region="us-east-1",
            aws_access_key="ak",
            aws_secret_key="sk",
            aws_session_token="st",
        )

    with patch("cohere.sagemaker_client.AwsClientV2.__init__", return_value=None), patch(
        "cohere.sagemaker_client.Client", side_effect=ImportError("sagemaker missing")
    ) as mock_cls_v2:
        client_v2 = SagemakerClientV2(
            aws_access_key="ak",
            aws_secret_key="sk",
            aws_session_token="st",
            aws_region="us-west-2",
        )
        assert client_v2.sagemaker_finetuning is None
        mock_cls_v2.assert_called_once_with(
            aws_region="us-west-2",
            aws_access_key="ak",
            aws_secret_key="sk",
            aws_session_token="st",
        )


def test_cohere_aws_client_uses_explicit_credentials_for_sagemaker_session() -> None:
    mock_boto3 = MagicMock()
    mock_boto_sess = MagicMock()
    mock_boto3.Session.return_value = mock_boto_sess
    mock_sagemaker = MagicMock()

    with patch("cohere.manually_maintained.cohere_aws.client.lazy_boto3", return_value=mock_boto3), patch(
        "cohere.manually_maintained.cohere_aws.client.lazy_sagemaker", return_value=mock_sagemaker
    ):
        client = CohereAwsClient(
            aws_region="us-east-1",
            mode=Mode.SAGEMAKER,
            aws_access_key="ak",
            aws_secret_key="sk",
            aws_session_token="st",
        )

    assert client._boto_session is mock_boto_sess
    mock_boto3.Session.assert_called_once_with(
        region_name="us-east-1",
        aws_access_key_id="ak",
        aws_secret_access_key="sk",
        aws_session_token="st",
    )
    mock_sagemaker.Session.assert_called_once_with(
        sagemaker_client=client._service_client,
        boto_session=mock_boto_sess,
    )
