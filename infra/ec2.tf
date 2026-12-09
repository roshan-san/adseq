data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"]

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }
}

resource "aws_key_pair" "main" {
  key_name   = "${var.project}-key"
  public_key = file(pathexpand("~/.ssh/adseq.pub"))
}

resource "aws_security_group" "ssh" {
  name = "${var.project}-ssh"

  ingress {
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["${var.my_ip}/32"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "tune" {
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = "m7i-flex.large"
  key_name               = aws_key_pair.main.key_name
  vpc_security_group_ids = [aws_security_group.ssh.id]

  root_block_device {
    volume_size = 30
    volume_type = "gp3"
  }
}

resource "aws_ec2_instance_state" "tune" {
  instance_id = aws_instance.tune.id
  state       = var.instance_state
}

output "aws_public_ip" {
  value = aws_instance.tune.public_ip
}

output "ssh" {
  value = "ssh -i ~/.ssh/adseq ubuntu@${aws_instance.tune.public_ip}"
}
