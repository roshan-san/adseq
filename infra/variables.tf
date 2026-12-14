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
variable "ssh_cidrs" {
  type        = list(string)
  description = "address blocks allowed to SSH in (your networks)"
}

variable "instance_state" {
  type        = string
  default     = "running"
  description = "running or stopped; stop the instance when idle to save money"

  validation {
    condition     = contains(["running", "stopped"], var.instance_state)
    error_message = "instance_state must be running or stopped"
  }
}
