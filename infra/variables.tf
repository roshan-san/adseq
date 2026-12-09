variable "region" {
  type = string

  default     = "us-east-1"
  description = "region"

}

variable "project" {
  type        = string
  default     = "adseq-ml"
  description = "name for creating resources , on this project name"
}
variable "my_ip" {
  type        = string
  description = "your public IP, allowed to SSH in"
}
